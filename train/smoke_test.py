"""CPU-only checks of data, models, losses and evaluation (no GPU is touched)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, time
from pathlib import Path
import torch
torch.set_num_threads(16)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shredbench import data as D
from shredbench.models import build, info_nce, jepa_loss, BACKBONES
from shredbench.evaluate import evaluate, solve_path, chain_accuracy

# 1. data: one batch per config and shape; neighbour pairs make sense
for c in ("strip", "cross", "micro"):
    for shape in ("flat", "curled"):
        s = D.PageStream(c, "train", (shape,), pixels=3e6, max_pieces=128, with_flat=True)
        t = time.time()
        b = D.collate(next(iter(s)))
        print(f"{c:5s} {shape:6s} x {tuple(b['x'].shape)} flat {tuple(b['flat'].shape)} "
              + " ".join(f"{d}:{len(ij)}" for d, (ij, w) in b["pairs"].items())
              + f"  pages {int(b['owner'].max()) + 1}  {time.time() - t:.1f}s", flush=True)
        for d, (ij, w) in b["pairs"].items():
            assert (b["owner"][ij[:, 0]] == b["owner"][ij[:, 1]]).all(), "pair across pages"

# 2. models: forward + loss + backward on a small cross batch, every backbone
b = D.collate(next(iter(D.PageStream("cross", "train", ("curled",), pixels=1.2e6, max_pieces=48, with_flat=True))))
for key in ("resnet50", "convnextv2_t", "effnetv2_s", "dinov3_s", "dinov3_b", "dinov2_s"):
    m = build("contrastive", key)
    t = time.time()
    loss, st = info_nce(m.vectors(b["x"]), b["pairs"], m.TERMS, m.logit_scale.exp())
    loss.backward()
    print(f"contrastive {key:13s} loss {loss.item():.3f} {st}  {time.time() - t:.1f}s", flush=True)
for key in ("dinov3_s",):
    m = build("jepa", key)
    t = time.time()
    pred = m.predict(b["x"])
    loss, st = jepa_loss(m, pred, b["flat"], b["box"], b["pairs"], ("right", "below"))
    loss.backward()
    m.ema(0.996)
    print(f"jepa        {key:13s} loss {loss.item():.3f} {st}  {time.time() - t:.1f}s", flush=True)
    T = m.targets(b["flat"], b["box"])
    assert all(torch.isfinite(v).all() for v in T.values())

# 3. evaluation: a few pages, flat and curled; strip reassembly; the pixel baseline
m = build("contrastive", "resnet50")
dev = torch.device("cpu")
for c in ("strip", "cross"):
    for shape in ("flat", "curled"):
        r = evaluate(m, c, shape, "val", 2, dev, workers=2)
        print("eval", c, shape, {k: v for k, v in r.items() if k in ("right", "below", "reassembly")}, flush=True)
for c in ("strip", "cross", "micro"):
    r = evaluate(None, c, "flat", "val", 3, dev, pixel=True)
    print("pixel", c, {k: (v["top1"] if isinstance(v, dict) and "top1" in v else v) for k, v in r.items()
                       if k in ("right", "below", "reassembly")}, flush=True)
# the solver on a perfect score matrix gives back the true order
S = torch.full((10, 10), -1.0)
for k in range(9):
    S[k, k + 1] = 1.0
perm = torch.randperm(10)
inv = torch.argsort(perm)
order = solve_path(S[perm][:, perm])
print("solver on a shuffled perfect chain:", [int(perm[o]) for o in order],
      chain_accuracy(order, torch.tensor([[int(inv[k]), int(inv[k + 1])] for k in range(9)])))
print("SMOKE_OK")
