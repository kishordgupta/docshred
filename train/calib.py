#!/usr/bin/env python3
"""Peak GPU memory and step time for every model on worst-case batches, without data.

Batches are filled exactly as PageStream fills them (pages are added until the pixel budget
is reached, so a batch can overshoot by one page), with random pixels and a grid of neighbour
pairs. Use it to pick --pixels for a GPU before launching the schedule.

  CUDA_VISIBLE_DEVICES=0 venv/bin/python calib.py --pixels 24e6
"""

import argparse
import json
import time

import torch

from shredbench import data as D
from shredbench.models import build, cap_gpu_memory, info_nce, jepa_loss

PIECES = {"strip": 37, "cross": 450, "micro": 512}   # pieces per training page (micro: subsampled)
MODELS = [("resnet50", "contrastive", "resnet50"), ("convnextv2_t", "contrastive", "convnextv2_t"),
          ("effnetv2_s", "contrastive", "effnetv2_s"), ("dinov3_s", "contrastive", "dinov3_s"),
          ("dinov3_b", "contrastive", "dinov3_b"), ("jepa_s", "jepa", "dinov3_s")]


def fake_page(config, shape, with_flat):
    spec, n = D.SPECS[config], PIECES[config]
    H, W = spec.curled if shape == "curled" else spec.flat
    cols = n if config == "strip" else 30
    pairs = {}
    for d in spec.dirs:
        if d == "right":
            ij = [(i, i + 1) for i in range(n - 1) if (i + 1) % cols]
        else:
            ij = [(i, i + cols) for i in range(n - cols)]
        pairs[d] = (torch.tensor(ij, dtype=torch.long).reshape(-1, 2), torch.ones(len(ij)))
    Hf, Wf = spec.flat
    return D.Page("fake", shape, torch.randint(0, 256, (n, 3, H, W), dtype=torch.uint8),
                  torch.randint(0, 256, (n, 3, Hf, Wf), dtype=torch.uint8) if with_flat else None,
                  torch.tensor([[2, 2, Wf - 2, Hf - 2]] * n) if with_flat else None,
                  torch.zeros(n, dtype=torch.bool), pairs)


def fake_batch(config, shape, pixels, with_flat):
    spec = D.SPECS[config]
    H, W = spec.curled if shape == "curled" else spec.flat
    pages, used = [], 0
    while used < pixels:
        pages.append(fake_page(config, shape, with_flat))
        used += PIECES[config] * H * W
    return D.collate(pages)


def step(model, method, batch, spec, device):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if method == "contrastive":
            vec = model.vectors(batch["x"])
            pairs = {d: (ij.to(device), w) for d, (ij, w) in batch["pairs"].items()}
            loss, _ = info_nce(vec, pairs, model.TERMS, model.logit_scale.exp().clamp(max=100))
        else:
            pred = model.predict(batch["x"])
            loss, _ = jepa_loss(model, pred, batch["flat"], batch["box"], batch["pairs"], spec.dirs)
    loss.backward()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", type=float, default=24e6)
    ap.add_argument("--configs", default="strip,cross,micro")
    ap.add_argument("--models", default=",".join(m[0] for m in MODELS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="calib.jsonl")
    ap.add_argument("--grad-ckpt", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda:0")
    cap_gpu_memory(device)
    want = a.models.split(",")
    for name, method, bb in [m for m in MODELS if m[0] in want]:
        model = build(method, bb, pretrained=False, grad_ckpt=a.grad_ckpt).to(device)
        opt = torch.optim.AdamW(model.param_groups(3e-4, 1e-4, 0.05))
        for config in a.configs.split(","):
            spec = D.SPECS[config]
            for shape in ("flat", "curled"):
                batch = fake_batch(config, shape, a.pixels, method == "jepa")
                rec = {"model": name, "config": config, "shape": shape, "pixels": a.pixels, "grad_ckpt": a.grad_ckpt,
                       "pieces": int(batch["x"].shape[0])}
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    b = {k: (v.to(device, non_blocking=True) if k in ("x", "flat", "box") and v is not None else v)
                         for k, v in batch.items()}          # uint8, as train.py sends it
                    times = []
                    for r in range(a.reps + 1):
                        torch.cuda.synchronize()
                        t = time.time()
                        opt.zero_grad(set_to_none=True)
                        step(model, method, b, spec, device)
                        opt.step()
                        if method == "jepa":
                            model.ema(0.996)
                        torch.cuda.synchronize()
                        if r:
                            times.append(time.time() - t)
                    rec.update(peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                               sec_per_step=round(sum(times) / len(times), 3))
                except torch.OutOfMemoryError:
                    rec.update(peak_gb="OOM")
                    opt.zero_grad(set_to_none=True)
                print(json.dumps(rec), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                del batch
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
