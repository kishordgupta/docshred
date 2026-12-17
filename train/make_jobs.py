#!/usr/bin/env python3
"""Write jobs.txt: every model trained on every shredder, then scored on the full test split.

Per shredder (strip, cross, micro):
  CNNs        resnet50, convnextv2_t, effnetv2_s          contrastive, flat + curled
  ViTs        dinov3_s, dinov3_b                          contrastive, flat + curled
  JEPA        jepa_s      Shred-JEPA (DINOv3-S encoder), no negatives; scored by its own predictions
              jepa_s_ft   the Shred-JEPA encoder fine-tuned contrastively (vs dinov3_s: what JEPA adds)
  ablation    dinov3_s_flat   trained on flat pieces only, to measure what curl costs
"""

import argparse

MODELS = [  # run suffix, method, backbone, extra flags
    ("resnet50", "contrastive", "resnet50", "--bb-lr 2e-4"),
    ("convnextv2_t", "contrastive", "convnextv2_t", "--bb-lr 1e-4"),
    ("effnetv2_s", "contrastive", "effnetv2_s", "--bb-lr 2e-4"),
    ("dinov3_s", "contrastive", "dinov3_s", "--bb-lr 5e-5"),
    ("dinov3_b", "contrastive", "dinov3_b", "--bb-lr 3e-5"),
    ("jepa_s", "jepa", "dinov3_s", "--bb-lr 1e-4"),
    ("dinov3_s_flat", "contrastive", "dinov3_s", "--bb-lr 5e-5 --shapes flat"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--max-minutes", type=int, default=360)
    ap.add_argument("--configs", default="strip,cross,micro")
    ap.add_argument("--out", default="jobs.txt")
    ap.add_argument("--train-extra", default="", help="more train.py flags, e.g. --slice-pixels 4e6 --grad-ckpt")
    ap.add_argument("--env", default="", help="prefix for every command, e.g. DOCSHRED_MAX_GPU_GB=14")
    a = ap.parse_args()
    py = (a.env + " " if a.env else "") + "venv/bin/python"
    lines = []
    for c in a.configs.split(","):
        base = f"--config {c} --steps {a.steps} --max-minutes {a.max_minutes} --device cuda:0"
        base += f" {a.train_extra}" if a.train_extra else ""
        names = []
        for suffix, method, bb, extra in MODELS:
            name = f"{c}_{suffix}"
            lines.append(f"{name}\t-\t{py} train.py {base} --method {method} --backbone {bb} {extra} --out runs/{name}")
            names.append(name)
        name = f"{c}_jepa_s_ft"
        lines.append(f"{name}\t{c}_jepa_s\t{py} train.py {base} --method contrastive --backbone dinov3_s "
                     f"--bb-lr 5e-5 --init runs/{c}_jepa_s/last.pt --out runs/{name}")
        names.append(name)
        for name in names:   # score each run on the full test split, flat and curled
            ev = " && ".join(f"{py} -m shredbench.evaluate --run runs/{name}/best.pt --config {c} --shape {s} "
                             f"--split test --device cuda:0" for s in ("flat", "curled"))
            lines.append(f"{name}_test\t{name}\t{ev}")
    with open(a.out, "w") as f:
        f.write("# name\tneeds\tcommand   (made by make_jobs.py)\n" + "\n".join(lines) + "\n")
    print(f"{len(lines)} jobs -> {a.out}")


if __name__ == "__main__":
    main()
