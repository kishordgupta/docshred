"""Piece encoders and the two kinds of neighbour scorers.

Every scorer maps a batch of piece canvases to named unit vectors, and scores a
pair (i, j) in a direction as the mean of dot products between named vectors of i
and of j. That keeps evaluation the same for every model:

  TwoTower    side embeddings L, R, T, B; right(i, j) = R_i . L_j, below(i, j) = B_i . T_j
  ShredJEPA   predicted flat latents of a piece's own sides and of its neighbours;
              right(i, j) = mean(nbR_i . selfL_j, selfR_i . nbL_j), and so on
"""

import copy
import math
import os

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# Backbones benchmarked, by family. All load ImageNet or self-supervised weights from the Hub.
BACKBONES = {
    "resnet50": "resnet50.a1_in1k",                                  # CNN reference
    "convnextv2_t": "convnextv2_tiny.fcmae_ft_in22k_in1k",            # modern CNN
    "effnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",               # efficient CNN
    "dinov3_s": "vit_small_patch16_dinov3.lvd1689m",                 # ViT-S/16, self-supervised
    "dinov3_b": "vit_base_patch16_dinov3.lvd1689m",                  # ViT-B/16, self-supervised
    "dinov2_s": "vit_small_patch14_reg4_dinov2.lvd142m",             # fallback if DINOv3 is unavailable
    "dinov2_b": "vit_base_patch14_reg4_dinov2.lvd142m",
    "vit_s_scratch": "vit_small_patch16_224",                        # same ViT-S, no pretraining
}


def sincos_2d(h, w, dim, stride, device):
    """2D sin-cos position code of token centres, in canvas pixels from the canvas middle."""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5 - h / 2) * stride
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5 - w / 2) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    q = dim // 4
    freq = 1.0 / (64.0 ** (torch.arange(q, device=device, dtype=torch.float32) / q))   # periods ~6 px .. 400 px
    ang_x, ang_y = xx.reshape(-1, 1) * freq / 4, yy.reshape(-1, 1) * freq / 4
    return torch.cat([ang_x.sin(), ang_x.cos(), ang_y.sin(), ang_y.cos()], 1)          # (h*w) x dim


class Backbone(nn.Module):
    """A timm model as a token encoder: uint8 canvases in, (tokens B x N x C, grid h, w, stride) out."""

    def __init__(self, key, pretrained=True):
        super().__init__()
        name = BACKBONES.get(key, key)
        kw = dict(pretrained=pretrained, num_classes=0)
        self.is_vit = any(s in name for s in ("vit_", "dinov", "eva"))
        if self.is_vit:
            kw["dynamic_img_size"] = True
        else:
            kw["global_pool"] = ""
        self.m = timm.create_model(name, **kw)
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255)
        self.dim = self.m.num_features
        if self.is_vit:
            ps = self.m.patch_embed.patch_size
            self.patch = ps[0] if isinstance(ps, (tuple, list)) else ps
            self.prefix = getattr(self.m, "num_prefix_tokens", 1)

    def forward(self, x):
        x = (x.float() - self.mean) / self.std
        if self.is_vit:
            H, W = x.shape[-2:]
            ph, pw = (-H) % self.patch, (-W) % self.patch
            if ph or pw:   # pad right and bottom with the mean colour (zero after normalising)
                x = F.pad(x, (0, pw, 0, ph))
            h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
            t = self.m.forward_features(x)[:, self.prefix:]
            return t, h, w, self.patch
        f = self.m.forward_features(x)                       # B x C x h x w
        h, w = f.shape[-2:]
        return f.flatten(2).transpose(1, 2), h, w, x.shape[-2] / h


class AttnPool(nn.Module):
    """Learned queries attend over the tokens (with their positions): one vector per query."""

    def __init__(self, c_in, n_queries, dim=512, out=256, heads=8):
        super().__init__()
        self.proj = nn.Linear(c_in, dim)
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Parameter(torch.randn(n_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out))
        self.dim = dim

    def forward(self, tok, h, w, stride):
        kv = self.norm(self.proj(tok) + sincos_2d(h, w, self.dim, stride, tok.device).to(tok.dtype))
        q = self.q.unsqueeze(0).expand(tok.shape[0], -1, -1).to(kv.dtype)
        o, _ = self.attn(q, kv, kv, need_weights=False)
        return self.mlp(o + q)


class TwoTower(nn.Module):
    """Side embeddings: what a piece shows at its left, right, top and bottom edges."""

    SIDES = ("L", "R", "T", "B")
    TERMS = {"right": [("R", "L")], "below": [("B", "T")]}

    def __init__(self, backbone, pretrained=True, dim=256):
        super().__init__()
        self.backbone = Backbone(backbone, pretrained)
        self.head = AttnPool(self.backbone.dim, len(self.SIDES), out=dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def vectors(self, x):
        v = F.normalize(self.head(*self.backbone(x)).float(), dim=-1)
        return {s: v[:, k] for k, s in enumerate(self.SIDES)}

    def param_groups(self, lr, bb_lr, wd):
        bb = list(self.backbone.parameters())
        ids = {id(p) for p in bb}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": bb, "lr": bb_lr, "weight_decay": wd},
                {"params": rest, "lr": lr, "weight_decay": wd}]


def info_nce(vec, pairs, terms, scale):
    """Multi-positive InfoNCE in both directions, against every other piece in the batch."""
    losses, stats = [], {}
    for d, (ij, _) in pairs.items():
        if ij.numel() == 0:
            continue
        a, b = terms[d][0]
        S = scale * (vec[a] @ vec[b].T)
        n = S.shape[0]
        S = S.masked_fill(torch.eye(n, dtype=torch.bool, device=S.device), float("-inf"))
        pos = torch.zeros(n, n, dtype=torch.bool, device=S.device)
        pos[ij[:, 0], ij[:, 1]] = True
        for M, P in ((S, pos), (S.T, pos.T)):   # i -> its neighbours, and j -> the pieces it neighbours
            rows = P.any(1)
            Mr, Pr = M[rows], P[rows]
            losses.append((torch.logsumexp(Mr, 1) - torch.logsumexp(Mr.masked_fill(~Pr, float("-inf")), 1)).mean())
        with torch.no_grad():
            rows = pos.any(1)
            best_pos = S[rows].masked_fill(~pos[rows], float("-inf")).max(1).values
            stats[f"acc_{d}"] = (S[rows].max(1).values <= best_pos).float().mean().item()
    return torch.stack(losses).mean(), stats


# -------------------------------------------------------------------- JEPA --

class ShredJEPA(nn.Module):
    """Predict, from any view of a piece (flat or curled), the latents that a slowly
    moving target encoder gives the *flat* edges of the piece itself and of its
    neighbours. No pixels are reconstructed and no negatives are used; matching is
    agreement between predictions (an energy, in the JEPA sense).

    Target of a side = mean of the target encoder's layer-normed patch tokens over a
    band along that side of the flat piece (half its width for left/right; a square-ish
    band for top/bottom), weighted by how much of each patch lies in the band.
    """

    QUERIES = ("self_L", "self_R", "self_T", "self_B", "nb_R", "nb_L", "nb_B", "nb_T")
    TERMS = {"right": [("nb_R", "self_L"), ("self_R", "nb_L")],
             "below": [("nb_B", "self_T"), ("self_B", "nb_T")]}

    def __init__(self, backbone="dinov3_s", pretrained=True, depth=6, dim=384, heads=6):
        super().__init__()
        from timm.models.vision_transformer import Block
        self.enc = Backbone(backbone, pretrained)
        assert self.enc.is_vit, "Shred-JEPA uses a ViT encoder"
        self.tgt = copy.deepcopy(self.enc).requires_grad_(False)
        C = self.enc.dim
        self.inp = nn.Linear(C, dim)
        self.q = nn.Parameter(torch.randn(len(self.QUERIES), dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio=4.0, qkv_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, C)
        self.pos_dim = dim

    def predict(self, x):
        tok, h, w, stride = self.enc(x)
        z = self.inp(tok) + sincos_2d(h, w, self.pos_dim, stride, tok.device).to(tok.dtype)
        z = torch.cat([self.q.unsqueeze(0).expand(z.shape[0], -1, -1).to(z.dtype), z], 1)
        for blk in self.blocks:
            z = blk(z)
        return self.out(self.norm(z[:, :len(self.QUERIES)]))          # B x Q x C

    def vectors(self, x):
        p = F.normalize(self.predict(x).float(), dim=-1)
        return {q: p[:, k] for k, q in enumerate(self.QUERIES)}

    @torch.no_grad()
    def targets(self, flat, box):
        """Side latents of flat pieces from the target encoder: dict side -> B x C."""
        tok, h, w, ps = self.tgt(flat)
        tok = F.layer_norm(tok.float(), tok.shape[-1:])
        dev = tok.device
        cx0 = torch.arange(w, device=dev, dtype=torch.float32) * ps          # patch cells in canvas px
        cy0 = torch.arange(h, device=dev, dtype=torch.float32) * ps
        x0, y0, x1, y1 = (box[:, k].float().to(dev)[:, None] for k in range(4))
        pw, ph = x1 - x0, y1 - y0
        edge = torch.minimum(pw, ph / 4).clamp(min=ps / 2)                  # top/bottom band depth

        def overlap(a0, a1, c0):                                             # band [a0, a1] vs cells
            return (torch.minimum(a1, c0 + ps) - torch.maximum(a0, c0)).clamp(min=0)

        ox_full, oy_full = overlap(x0, x1, cx0), overlap(y0, y1, cy0)        # B x w, B x h
        bands = {
            "L": (overlap(x0, x0 + pw / 2, cx0), oy_full),
            "R": (overlap(x0 + pw / 2, x1, cx0), oy_full),
            "T": (ox_full, overlap(y0, y0 + edge, cy0)),
            "B": (ox_full, overlap(y1 - edge, y1, cy0)),
        }
        out = {}
        for s, (ox, oy) in bands.items():
            wgt = (oy[:, :, None] * ox[:, None, :]).flatten(1)               # B x (h*w), row-major like tokens
            wgt = wgt / wgt.sum(1, keepdim=True).clamp(min=1e-6)
            out[s] = F.layer_norm(torch.einsum("bn,bnc->bc", wgt, tok), tok.shape[-1:])
        return out

    @torch.no_grad()
    def ema(self, m):
        for pt, pe in zip(self.tgt.parameters(), self.enc.parameters()):
            pt.mul_(m).add_(pe.detach(), alpha=1 - m)

    def param_groups(self, lr, bb_lr, wd):
        enc = list(self.enc.parameters())
        ids = {id(p) for p in enc} | {id(p) for p in self.tgt.parameters()}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": enc, "lr": bb_lr, "weight_decay": wd},
                {"params": rest, "lr": lr, "weight_decay": wd}]


def best_partner(ij, w, n, reverse=False):
    """For each piece, its neighbour with the most shared edge (or -1). CPU tensors in, CPU out."""
    part, best = [-1] * n, [-1.0] * n
    src, dst = (ij[:, 1], ij[:, 0]) if reverse else (ij[:, 0], ij[:, 1])
    for a, b, ww in zip(src.tolist(), dst.tolist(), w.tolist()):
        if ww > best[a]:
            best[a], part[a] = ww, b
    return torch.tensor(part, dtype=torch.long)


def jepa_loss(model, pred, flat, box, pairs, dirs, var_w=0.1, cov_w=0.01):
    """L1 between predictions and target latents, plus a small variance/covariance term
    on the predictions (against collapse, as in C-JEPA / VICReg). `pairs` stay on the CPU."""
    T = model.targets(flat, box)
    n = pred.shape[0]
    Q = {q: pred[:, k].float() for k, q in enumerate(model.QUERIES)}
    use = [("self_L", None, "L"), ("self_R", None, "R")]
    jobs = []
    if "right" in dirs:
        ij, w = pairs["right"]
        jobs += [("nb_R", best_partner(ij, w, n), "L"), ("nb_L", best_partner(ij, w, n, True), "R")]
    if "below" in dirs:
        use += [("self_T", None, "T"), ("self_B", None, "B")]
        ij, w = pairs["below"]
        jobs += [("nb_B", best_partner(ij, w, n), "T"), ("nb_T", best_partner(ij, w, n, True), "B")]
    terms, stats = [], {}
    for q, part, side in use + jobs:
        if part is None:
            p, t = Q[q], T[side]
        else:
            part = part.to(pred.device)
            m = part >= 0
            if not m.any():
                continue
            p, t = Q[q][m], T[side][part[m]]
        l = F.smooth_l1_loss(p, t, beta=0.5)
        terms.append(l)
        stats[f"l_{q}"] = l.item()
    loss = torch.stack(terms).mean()
    reg = 0.0
    for q in model.QUERIES:
        z = Q[q] - Q[q].mean(0)
        std = torch.sqrt(z.var(0) + 1e-4)
        cov = (z.T @ z) / max(1, n - 1)
        off = cov - torch.diag(torch.diag(cov))
        reg = reg + var_w * F.relu(1 - std).mean() + cov_w * (off ** 2).sum() / z.shape[1]
    stats["pred_std"] = float(torch.stack([Q[q].detach().std(0).mean() for q in model.QUERIES]).mean())
    stats["tgt_std"] = float(torch.stack([T[s].std(0).mean() for s in T]).mean())
    return loss + reg / len(model.QUERIES), stats


def cap_gpu_memory(device):
    """Cap this process's GPU memory at DOCSHRED_MAX_GPU_GB (unset: no cap).

    For sharing a GPU with a server: past the cap this process gets the out-of-memory error,
    never the server.
    """
    gb = float(os.environ.get("DOCSHRED_MAX_GPU_GB") or 0)
    if gb > 0 and device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb / total), device)
        print(f"GPU memory capped at {gb:g} of {total:.0f} GB", flush=True)


def build(method, backbone, pretrained=True, init=None, grad_ckpt=False):
    model = ShredJEPA(backbone, pretrained) if method == "jepa" else TwoTower(backbone, pretrained)
    if init:   # start the encoder from a Shred-JEPA run (its context encoder)
        sd = torch.load(init, map_location="cpu", weights_only=True)["model"]
        enc = {k[len("enc."):]: v for k, v in sd.items() if k.startswith("enc.")}
        target = model.enc if method == "jepa" else model.backbone
        missing, unexpected = target.load_state_dict(enc, strict=False)
        assert not unexpected, unexpected
        if method == "jepa":
            model.tgt.load_state_dict(target.state_dict())
    if grad_ckpt:   # recompute activations in the backward pass: much less memory, ~30% slower
        (model.enc if method == "jepa" else model.backbone).m.set_grad_checkpointing(True)
    return model
