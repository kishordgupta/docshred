#!/usr/bin/env python3
"""Collect test results (runs/*/eval_*_test.json, runs/pixel/*.json, runs/vlm_*/rerank_*.json)
into results.md: one table per shredder, flat and curled side by side."""

import json
from collections import defaultdict
from pathlib import Path

FAMILY = {"pixel": "no learning", "resnet50": "CNN", "convnextv2_t": "CNN", "effnetv2_s": "CNN",
          "dinov3_s": "ViT", "dinov3_b": "ViT", "jepa_s": "JEPA", "jepa_s_ft": "JEPA + fine-tune",
          "dinov3_s_flat": "ViT, flat only"}
LONGER = (("_long_c2", ", +40k steps, 2/3 curled"), ("_long", ", +40k steps"))   # train.py --warm-start runs


def split_longer(m):
    """(base model, note) for a longer run continued from a base run; (m, "") otherwise."""
    for suffix, note in LONGER:
        if m.endswith(suffix) and m[:-len(suffix)] in FAMILY:
            return m[:-len(suffix)], note
    return m, ""


def family(m):
    base, note = split_longer(m)
    return FAMILY[base] + note if base in FAMILY else ""


def order(m):
    base, note = split_longer(m)
    return list(FAMILY).index(base) if base in FAMILY else 99, note


def pct(v):
    return "–" if v is None else f"{100 * v:.1f}"


def main(runs=Path("runs")):
    res = defaultdict(dict)                         # (config, model) -> shape -> result
    for f in sorted(runs.glob("*/eval_*_test.json")) + sorted(runs.glob("pixel/*_test.json")):
        r = json.loads(f.read_text())
        model = r["model"].split("_", 1)[1] if r["model"] != "pixel" else "pixel"
        res[(r["config"], model)][r["shape"]] = r
    out = ["# DocShred-Bench results (test split)\n",
           "Top-1: the share of pieces whose true neighbour scores highest among all pieces of the page. "
           "Reassembly (strips): share of correct neighbours in the solved order / share of perfect pages.\n"]
    for c in ("strip", "cross", "micro"):
        rows = [(m, v) for (cc, m), v in res.items() if cc == c]
        if not rows:
            continue
        dirs = ["right"] + (["below"] if c != "strip" else [])
        head = ["Model", "Family"]
        for s in ("flat", "curled"):
            head += [f"{s} {d} top-1" for d in dirs] + [f"{s} {d} top-1 (inked)" for d in dirs]
            if c == "strip":
                head += [f"{s} reassembly", f"{s} perfect pages"]
        out += [f"\n## {c}\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for m, v in sorted(rows, key=lambda t: order(t[0])):
            cells = [m, family(m)]
            for s in ("flat", "curled"):
                r = v.get(s, {})
                cells += [pct(r.get(d, {}).get("top1")) for d in dirs]
                cells += [pct(r.get(d, {}).get("top1_inked")) for d in dirs]
                if c == "strip":
                    re = r.get("reassembly", {})
                    cells += [pct(re.get("neighbour_accuracy")), pct(re.get("perfect_pages"))]
            out.append("| " + " | ".join(cells) + " |")
    vlm = sorted(runs.glob("vlm_*/rerank_*_test.json"))
    if vlm:
        out += ["\n## VLM judge (re-ranking the top 5 of a vision model)\n",
                "Blend: judge score + alpha x ranker score. Alpha is chosen on validation pages when the run "
                "has them (shown); otherwise it is the fixed default (5).\n",
                "| Run | Layout | Config | Shape | Direction | Pages | Vision top-1 | Judge top-1 | Blend top-1 | "
                "Alpha | True neighbour in top 5 |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for f in vlm:
            r = json.loads(f.read_text())
            vf = f.with_name(f.name.replace("_test.json", "_val.json"))
            v = json.loads(vf.read_text()) if vf.exists() else None
            for d in ("right", "below"):
                if d not in r:
                    continue
                x, blend, alpha = r[d], r[d]["blend_top1"], "5"
                if v and d in v:
                    grid = {k.split("@")[1]: s for k, s in v[d].items() if k.startswith("blend_top1@")}
                    if grid:
                        alpha = max(grid, key=lambda a: (grid[a], -float(a)))
                        blend = x.get(f"blend_top1@{alpha}", blend)
                out.append(f"| {f.parent.name} | {r.get('layout', 'pair')} | {r['config']} | {r['shape']} | {d} | "
                           f"{r['pages']} | {pct(x['vision_top1'])} | {pct(x['judge_top1'])} | {pct(blend)} | "
                           f"{alpha} | {pct(x['in_top_k'])} |")
    Path("results.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
