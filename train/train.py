#!/usr/bin/env python3
"""Train a DocShred neighbour scorer on one GPU.

  contrastive  a CNN or ViT backbone with side embeddings, multi-positive InfoNCE
               against every other piece in the batch (pages give hard negatives)
  jepa         Shred-JEPA: predict the flat side latents of a piece and of its
               neighbours from any view of it; EMA target encoder; no negatives

  python train.py --config strip --method contrastive --backbone convnextv2_t --out runs/strip_convnextv2_t
  python train.py --config cross --method jepa --backbone dinov3_s --out runs/cross_jepa_s
  python train.py --config cross --method contrastive --backbone dinov3_s --init runs/cross_jepa_s/last.pt ...
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shredbench import data as D               # noqa: E402
from shredbench.evaluate import evaluate      # noqa: E402
from shredbench.models import build, cap_gpu_memory, info_nce, jepa_loss   # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=list(D.SPECS))
    ap.add_argument("--method", default="contrastive", choices=["contrastive", "jepa"])
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--no-pretrained", action="store_true", help="random initial weights")
    ap.add_argument("--init", help="start the encoder from a Shred-JEPA checkpoint")
    ap.add_argument("--warm-start", help="start every weight from a finished run of the same method and backbone, "
                                         "with a fresh optimizer and learning-rate schedule (train it longer)")
    ap.add_argument("--shapes", default="flat,curled", help="what to train on: flat, curled or both")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4, help="heads and predictor")
    ap.add_argument("--bb-lr", type=float, default=1e-4, help="backbone / encoder")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--pixels", type=float, default=24e6, help="canvas pixels per batch")
    ap.add_argument("--slice-pixels", type=float, default=0,
                    help="load batches of this many pixels and add up their gradients until --pixels make a step "
                         "(fits a small share of a GPU); 0: one batch per step")
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute activations in backward: less memory, slower")
    ap.add_argument("--max-pieces", type=int, default=512, help="pieces kept per page (big pages are subsampled)")
    ap.add_argument("--ema", default="0.996,1.0", help="JEPA target momentum, start,end")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-pages", type=int, default=60, help="validation pages per shape")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (and save) after this long; 0: no limit")
    return ap.parse_args()


def lr_at(step, args):
    if step < args.warmup:
        return (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def to_device(batch, device):
    out = dict(batch)
    for k in ("x", "flat", "box"):
        if out[k] is not None:
            out[k] = out[k].to(device, non_blocking=True)
    return out


def main():
    args = parse()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    shapes = tuple(args.shapes.split(","))
    spec = D.SPECS[args.config]

    cap_gpu_memory(device)
    model = build(args.method, args.backbone, pretrained=not args.no_pretrained, init=args.init,
                  grad_ckpt=args.grad_ckpt).to(device)
    if args.warm_start and not (out / "last.pt").exists():  # a restarted run resumes from its own last.pt below
        model.load_state_dict(torch.load(args.warm_start, map_location="cpu", weights_only=True)["model"])
        print(f"warm start from {args.warm_start}", flush=True)
    opt =torch.optim.AdamW(model.param_groups(args.lr, args.bb_lr, args.wd), betas=(0.9, 0.98))
    base = [g["lr"] for g in opt.param_groups]
    step, best = 0, -1.0
    if (out / "last.pt").exists():                          # resume
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
        print(f"resumed at step {step}", flush=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"{args.method} {args.backbone} on {args.config} ({'+'.join(shapes)}): {n_params:.1f}M trainable params",
          flush=True)

    stream = D.PageStream(args.config, "train", shapes, args.slice_pixels or args.pixels, args.max_pieces,
                          with_flat=args.method == "jepa", seed=args.seed + step)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=args.workers, collate_fn=D.collate,
                                         prefetch_factor=4, persistent_workers=True, pin_memory=True)
    ema0, ema1 = map(float, args.ema.split(","))
    log = open(out / "log.jsonl", "a")
    t0, t_start, seen = time.time(), time.time(), 0

    def save(name):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                    "args": vars(args)}, out / name)

    model.train()
    batches = iter(loader)                                  # collated in the workers
    while step < args.steps:
        f = lr_at(step, args)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        opt.zero_grad(set_to_none=True)
        got = 0.0
        while got < args.pixels:          # one batch; with --slice-pixels, slices until the step's pixels
            batch = to_device(next(batches), device)
            px = batch["x"].shape[0] * batch["x"].shape[2] * batch["x"].shape[3]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if args.method == "contrastive":
                    vec = model.vectors(batch["x"])
                    pairs = {d: (ij.to(device), w) for d, (ij, w) in batch["pairs"].items()}
                    scale = model.logit_scale.exp().clamp(max=100)
                    loss, stats = info_nce(vec, pairs, model.TERMS, scale)
                    stats["temp"] = float(1 / scale.detach())
                else:
                    pred = model.predict(batch["x"])
                    loss, stats = jepa_loss(model, pred, batch["flat"], batch["box"], batch["pairs"], spec.dirs)
            (loss * min(1.0, px / args.pixels)).backward()
            got += px
            seen += batch["x"].shape[0]
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if args.method == "jepa":
            m = ema1 - (ema1 - ema0) * (math.cos(math.pi * step / args.steps) + 1) / 2
            model.ema(m)
        step += 1

        if step % 50 == 0:
            dt = time.time() - t0
            rec = {"step": step, "loss": round(loss.item(), 4), "lr": opt.param_groups[-1]["lr"],
                   "grad_norm": round(float(gn), 3), "pieces_per_s": round(seen / dt, 1), "shape": batch["shape"],
                   "batch_pieces": int(batch["x"].shape[0]), **{k: round(v, 4) for k, v in stats.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            t0, seen = time.time(), 0

        done = step >= args.steps or (args.max_minutes and time.time() - t_start > args.max_minutes * 60)
        if step % args.val_every == 0 or done:
            res = {s: evaluate(model, args.config, s, "val", args.val_pages, device, workers=4, solve=False)
                   for s in ("flat", "curled")}
            score = sum(res[s][d]["top1"] for s in res for d in spec.dirs if d in res[s]) / (2 * len(spec.dirs))
            rec = {"step": step, "val_top1_mean": round(score, 4),
                   **{f"val_{s}_{d}_top1": round(res[s][d]["top1"], 4) for s in res for d in spec.dirs if d in res[s]}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if score > best:
                best = score
                save("best.pt")
            save("last.pt")
            model.train()
        if done:
            break
    save("last.pt")
    print(f"done at step {step}; best mean val top-1 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
