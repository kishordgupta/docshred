"""DocShred-Bench evaluation.

For every page: score every ordered pair of its pieces in each direction, then
  * neighbour ranking: for each piece that has a neighbour, where does its best true
    neighbour rank among all other pieces of the page? (top-1, top-5, MRR), for all
    pieces and for pieces that carry print ("inked": the piece or its neighbour);
  * strip-cut reassembly: the order of strips that maximises the summed right-scores
    (an asymmetric travelling-salesman path, solved with LKH via elkai); scored by the
    share of correct neighbours in the order and the share of perfectly reassembled pages.

    python -m shredbench.evaluate --run runs/strip_convnextv2_t/best.pt --config strip --shape curled
    python -m shredbench.evaluate --pixel --config strip --shape flat
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import data as D


# ------------------------------------------------------------------ scoring --

@torch.no_grad()
def model_vectors(model, x, device, chunk=512):
    out = defaultdict(list)
    for k in range(0, x.shape[0], chunk):
        xb = x[k:k + chunk].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = model.vectors(xb)
        for name, t in v.items():
            out[name].append(t.float())
    return {name: torch.cat(t) for name, t in out.items()}


def score_matrix(vec, terms):
    S = sum(vec[a] @ vec[b].T for a, b in terms) / len(terms)
    S.fill_diagonal_(float("-inf"))      # a piece is never its own neighbour
    return S


def pixel_scores(row, spec):
    """No learning: compare the print just inside facing cut edges (flat pieces only).

    right: luminance 2 px inside each row's last paper pixel vs 2 px inside the next
           piece's first, rows aligned at the top (strips only: other pieces don't share a top).
    below: the same down each column, columns aligned at the left.
    """
    from PIL import Image
    import io
    ims = [np.asarray(Image.open(io.BytesIO(p["image"]["bytes"])).convert("RGBA"), dtype=np.float32)
           for p in row["pieces"]]

    def profiles(axis_last):
        first, last = [], []
        for a in ims:
            al, lum = a[..., 3] > 128, a[..., :3].mean(-1) - 250
            if not axis_last:
                al, lum = al.T, lum.T
            n = al.shape[1]
            has = al.any(1)
            lo = np.where(has, al.argmax(1), 0)
            hi = np.where(has, n - 1 - al[:, ::-1].argmax(1), 0)
            rows = np.arange(al.shape[0])
            first.append(np.where(has, lum[rows, np.minimum(lo + 2, hi)], 0))
            last.append(np.where(has, lum[rows, np.maximum(hi - 2, lo)], 0))
        L = max(len(f) for f in first)
        pad = lambda v: torch.tensor(np.stack([np.pad(x, (0, L - len(x))) for x in v]))
        return pad(first), pad(last), L

    out = {}
    if "right" in spec.dirs and row["cut_length_mm"] is None:
        first, last, L = profiles(True)
        out["right"] = -torch.cdist(last, first) ** 2 / L
    if "below" in spec.dirs:
        first, last, L = profiles(False)
        out["below"] = -torch.cdist(last, first) ** 2 / L
    for S in out.values():
        S.fill_diagonal_(float("-inf"))
    return out


# ------------------------------------------------------------------ metrics --

def ranks(S, ij):
    """Rank (1 = first) of each query piece's best true neighbour among all other pieces."""
    n = S.shape[0]
    pos = torch.zeros(n, n, dtype=torch.bool)
    pos[ij[:, 0], ij[:, 1]] = True
    q = torch.nonzero(pos.any(1)).flatten()
    Sq = S[q]
    best = Sq.masked_fill(~pos[q], float("-inf")).max(1).values
    r = 1 + (Sq > best[:, None]).sum(1)
    partner_ink = pos[q]
    return q, r, partner_ink


def solve_path(S):
    """Order of pieces maximising the summed scores of consecutive pairs (ATSP path)."""
    n = S.shape[0]
    if n <= 2:
        return list(range(n)) if n < 2 or S[0, 1] >= S[1, 0] else [1, 0]
    s = S.clone()
    s.fill_diagonal_(0)
    finite = torch.isfinite(s)
    lo, hi = s[finite].min(), s[finite].max()
    cost = ((hi - s) / max(float(hi - lo), 1e-9) * 1e5).round().clamp(0, 1e6).long().numpy()
    m = np.zeros((n + 1, n + 1), dtype=np.int64)          # node n: a dummy that opens and closes the path
    m[:n, :n] = cost
    try:
        import elkai
        tour = elkai.DistanceMatrix(m.tolist()).solve_tsp(runs=4)
        tour = tour[:-1] if len(tour) > 1 and tour[0] == tour[-1] else tour
        k = tour.index(n)
        return tour[k + 1:] + tour[:k]
    except ImportError:   # greedy fallback: best start, then always the best next piece
        best, best_val = None, -np.inf
        for start in range(n):
            path, used, val = [start], {start}, 0.0
            while len(path) < n:
                row = S[path[-1]].clone()
                row[list(used)] = float("-inf")
                j = int(row.argmax())
                val += float(row[j])
                path.append(j)
                used.add(j)
            if val > best_val:
                best, best_val = path, val
        return best


def chain_accuracy(order, ij):
    truth = set(map(tuple, ij.tolist()))
    good = sum((a, b) in truth for a, b in zip(order, order[1:]))
    return good / max(1, len(order) - 1), good == len(order) - 1


# ------------------------------------------------------------------ running --

def evaluate(model, config, shape, split="val", limit=None, device=None, workers=8, pixel=False,
             per_page=None, solve=True):
    """Score `limit` pages (all if None) of one config and shape. Returns a dict of metrics."""
    spec = D.SPECS[config]
    picks = D.eval_picks(config, split, limit)
    stream = D.EvalStream(config, shape, picks, with_row=pixel)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=0 if pixel else workers,
                                         prefetch_factor=None if pixel else 4)
    if model is not None:
        model.eval()
    acc = defaultdict(lambda: defaultdict(list))
    recon, perfect, t0, pages = [], [], time.time(), 0
    fh = open(per_page, "w") if per_page else None
    for page, row in loader:
        if pixel:
            Ss = pixel_scores(row[0], spec)
        else:
            vec = model_vectors(model, page.x, device)
            Ss = {d: score_matrix(vec, model.TERMS[d]).cpu() for d in spec.dirs}
        rec = {"page_id": page.page_id, "n": int(page.x.shape[0])}
        for d, S in Ss.items():
            ij = page.pairs[d][0]
            if ij.numel() == 0:
                continue
            q, r, pmask = ranks(S, ij)
            inked = page.ink[q] | (pmask & page.ink[None, :]).any(1)
            acc[d]["rank"].append(r)
            acc[d]["inked"].append(inked)
            rec[f"top1_{d}"] = float((r == 1).float().mean())
            if d == "right" and config == "strip" and solve:
                a, ok = chain_accuracy(solve_path(S), ij)
                recon.append(a)
                perfect.append(ok)
                rec["reassembly"] = a
        pages += 1
        if fh:
            fh.write(json.dumps(rec) + "\n")
    if fh:
        fh.close()
    res = {"config": config, "shape": shape, "split": split, "pages": pages,
           "seconds_per_page": round((time.time() - t0) / max(1, pages), 3)}
    for d, v in acc.items():
        r, ink = torch.cat(v["rank"]).float(), torch.cat(v["inked"])
        res[d] = {"queries": int(r.numel()), "top1": float((r == 1).float().mean()),
                  "top5": float((r <= 5).float().mean()), "mrr": float((1 / r).mean()),
                  "inked_share": float(ink.float().mean()),
                  "top1_inked": float((r[ink] == 1).float().mean()) if ink.any() else None,
                  "top1_blank": float((r[~ink] == 1).float().mean()) if (~ink).any() else None}
    if recon:
        res["reassembly"] = {"neighbour_accuracy": float(np.mean(recon)), "perfect_pages": float(np.mean(perfect))}
    return res


def load_run(path, device):
    """A trained model from a checkpoint (best.pt) or from an exported folder (config.json + model.safetensors)."""
    from .models import build
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file
        a, weights = json.loads((path / "config.json").read_text()), load_file(path / "model.safetensors")
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        a, weights = ck["args"], ck["model"]
    model = build(a["method"], a["backbone"], pretrained=False)
    model.load_state_dict(weights)
    return model.to(device).eval(), a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="a trained model: checkpoint (best.pt) or exported folder")
    ap.add_argument("--pixel", action="store_true", help="the no-learning edge-pixel baseline (flat only)")
    ap.add_argument("--config", required=True, choices=list(D.SPECS))
    ap.add_argument("--shape", default="flat", choices=["flat", "curled"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="pages to score (0: all)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8,
                    help="CPU threads for this process; torch's default (every core) makes parallel tests "
                         "spin hundreds of threads on small per-page sums and starve the machine")
    ap.add_argument("--out", help="results JSON (default: next to the checkpoint)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    from .models import cap_gpu_memory
    cap_gpu_memory(device)
    if args.pixel:
        model, name = None, "pixel"
        out = Path(args.out or f"runs/pixel/{args.config}_{args.shape}_{args.split}.json")
    else:
        model, a = load_run(args.run, device)
        folder = Path(args.run) if Path(args.run).is_dir() else Path(args.run).parent
        name = folder.name
        out = Path(args.out or folder / f"eval_{args.config}_{args.shape}_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    res = evaluate(model, args.config, args.shape, args.split, args.limit or None, device, args.workers,
                   pixel=args.pixel, per_page=str(out.with_suffix(".pages.jsonl")))
    res["model"] = name
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
