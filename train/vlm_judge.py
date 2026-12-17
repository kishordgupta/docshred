#!/usr/bin/env python3
"""VLM judge for DocShred: shown two pieces side by side (or one above the other), does
the second continue the first across the cut? A Qwen3.5 vision-language model fine-tuned
with LoRA answers yes or no; its probability of "yes" re-ranks a vision model's top
candidates, using what a VLM adds: reading the words and letters cut in half.

  python vlm_judge.py mine   --config strip --ranker runs/strip_dinov3_s/best.pt --pages 4000
  python vlm_judge.py train  --config strip --model Qwen/Qwen3.5-2B --out runs/vlm_strip_q35_2b
  python vlm_judge.py rerank --config strip --shape curled --adapter runs/vlm_strip_q35_2b/best \\
                             --ranker runs/strip_dinov3_s/best.pt --limit 200
"""

import argparse
import io
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

# transformers would otherwise download compiled "hub kernels" on first use (and fail offline);
# the locally installed flash-linear-attention already covers Qwen3.5's linear-attention layers.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shredbench import data as D                                   # noqa: E402

SCALE = {"strip": 1.0, "cross": 2.0, "micro": 3.0}   # VLMs read small print better a little enlarged
MAX_SIDE = 1280                                      # curled strips can be big: cap the pair image
ALPHAS = (0, 0.3, 1, 3, 10, 30, 100, 300, 1000)      # blend weights of the ranker's score, tried in rerank
PROMPTS = {
    "pair": {
        "right": "This image shows two pieces of a shredded printed page, side by side. Was the right piece "
                 "cut directly from the right edge of the left piece, so that the print continues across the "
                 "cut between them? Answer yes or no.",
        "below": "This image shows two pieces of a shredded printed page, one above the other. Was the lower "
                 "piece cut directly from the bottom edge of the upper piece, so that the print continues "
                 "across the cut between them? Answer yes or no.",
    },
    "seam": {
        "right": "This image shows, enlarged, the cut between two pieces of a shredded printed page: a band "
                 "along the right edge of one piece next to a band along the left edge of another; a long cut "
                 "is folded into columns that read left to right. Were these two edges cut from each other, so "
                 "that the paper edges fit and the print continues across the cut? Answer yes or no.",
        "below": "This image shows, enlarged, the cut between two pieces of a shredded printed page: a band "
                 "along the bottom edge of one piece above a band along the top edge of another; a long cut "
                 "is folded into rows that read top to bottom. Were these two edges cut from each other, so "
                 "that the paper edges fit and the print continues across the cut? Answer yes or no.",
    },
}


# ------------------------------------------------------------------- pairs --

def scaled(img, s):
    return img if s == 1 else img.convert("RGBa").resize(
        (max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR).convert("RGBA")


def pair_image(a, b, d, config, shape, bg=(128, 128, 128), pad=8, scale=None, max_side=MAX_SIDE):
    """Two RGBA pieces, touching: side by side for `right`, stacked for `below`.
    Flat strips are top-aligned (strips start together); otherwise centred."""
    s = SCALE[config] if scale is None else scale
    a, b = scaled(a, s), scaled(b, s)
    if d == "right":
        W, H = a.width + b.width + 2 * pad, max(a.height, b.height) + 2 * pad
        top = shape == "flat" and config == "strip"
        ya = pad if top else (H - a.height) // 2
        yb = pad if top else (H - b.height) // 2
        spots = ((a, pad, ya), (b, pad + a.width, yb))
    else:
        W, H = max(a.width, b.width) + 2 * pad, a.height + b.height + 2 * pad
        left = shape == "flat"
        xa = pad if left else (W - a.width) // 2
        xb = pad if left else (W - b.width) // 2
        spots = ((a, xa, pad), (b, xb, pad + a.height))
    out = Image.new("RGB", (W, H), bg)
    for im, x, y in spots:
        out.paste(im, (x, y), im)
    if max_side and max(out.size) > max_side:
        f = max_side / max(out.size)
        out = out.resize((round(out.width * f), round(out.height * f)), Image.BILINEAR)
    return out


# The `pair` layout shows both whole pieces, so at a VLM's 32-pixel tokens the cut is sub-token:
# a strip pair (2 x ~40 px wide, ~2000 tall) squeezed under 1280 px is 2 tokens wide, and a
# cross pair is 4. What decides a match (torn edges that interlock, strokes that carry on) is
# 1-3 px wide. The `seam` layout keeps only a band either side of the cut, at native resolution,
# folds a long seam into side-by-side segments, then enlarges it.
SEAM = {               # config: (half-band across the cut, fold length along it, enlargement)
    "strip": (48, 256, 1.5),
    "cross": (40, 512, 4.0),
    "micro": (48, 512, 6.0),
}


def seam_image(a, b, d, config, shape, bg=(128, 128, 128), pad=8, gutter=6):
    band, fold, s = SEAM[config]
    full = pair_image(a, b, d, config, shape, bg=bg, pad=pad, scale=1.0, max_side=None)
    if d == "right":
        cut = pad + a.width                          # where the second piece's box starts
        seam = full.crop((max(0, cut - band), 0, min(full.width, cut + band), full.height))
        k = math.ceil(seam.height / fold)
        if k > 1:                                    # long seam: columns of `fold` px, side by side
            out = Image.new("RGB", (k * seam.width + (k - 1) * gutter, fold), bg)
            for i in range(k):
                out.paste(seam.crop((0, i * fold, seam.width, min(seam.height, (i + 1) * fold))),
                          (i * (seam.width + gutter), 0))
            seam = out
    else:
        cut = pad + a.height
        seam = full.crop((0, max(0, cut - band), full.width, min(full.height, cut + band)))
        k = math.ceil(seam.width / fold)
        if k > 1:                                    # long seam: rows of `fold` px, stacked
            out = Image.new("RGB", (fold, k * seam.height + (k - 1) * gutter), bg)
            for i in range(k):
                out.paste(seam.crop((i * fold, 0, min(seam.width, (i + 1) * fold), seam.height)),
                          (0, i * (seam.height + gutter)))
            seam = out
    return seam.resize((round(seam.width * s), round(seam.height * s)), Image.BICUBIC) if s != 1 else seam


def make_image(layout, a, b, d, config, shape):
    return (seam_image if layout == "seam" else pair_image)(a, b, d, config, shape)


class PairStream(torch.utils.data.IterableDataset):
    """Balanced yes/no pairs from training pages. Negatives: half the ranker's top wrong
    candidates (if mined), half random pieces of the same page."""

    def __init__(self, config, split="train", shapes=("flat", "curled"), hard=None, per_page=4, seed=0,
                 layout="pair"):
        self.config, self.spec, self.split, self.shapes = config, D.SPECS[config], split, shapes
        self.hard, self.per_page, self.seed, self.layout = hard or {}, per_page, seed, layout
        self.groups = [(f, g) for f in D.files(config, "flat", split)
                       for g in range(pq.ParquetFile(f).metadata.num_row_groups)]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        groups = self.groups[wid::nw]
        while True:
            rng.shuffle(groups)
            for f, g in groups:
                fr = pq.ParquetFile(f).read_row_group(g).to_pylist()
                cf = f.replace(f"/{self.config}/", f"/{self.config}_curled/")
                cr = pq.ParquetFile(cf).read_row_group(g).to_pylist() if "curled" in self.shapes else None
                for k, row in enumerate(fr):
                    shape = rng.choice(self.shapes)
                    view = row if shape == "flat" else cr[k]
                    yield from self.page_pairs(row, view, shape, rng)

    def page_pairs(self, row, view, shape, rng):
        nb = D.neighbours(row["pieces"])
        n = len(row["pieces"])
        hard = self.hard.get(row["page_id"], {})
        for _ in range(self.per_page):
            d = rng.choice(self.spec.dirs)
            if not nb[d]:
                continue
            i, j, _ = rng.choice(nb[d])
            truth = {b for a, b, _ in nb[d] if a == i}
            if rng.random() < 0.5:
                label, jj = 1, j
            else:
                label = 0
                cands = [c for c in hard.get(d, {}).get(str(i), []) if c not in truth]
                if not cands or rng.random() < 0.5:
                    cands = [c for c in range(n) if c != i and c not in truth]
                jj = rng.choice(cands)
            a, b = D.decode(view["pieces"][i]), D.decode(view["pieces"][jj])
            yield {"image": make_image(self.layout, a, b, d, self.config, shape), "dir": d, "label": label,
                   "layout": self.layout}


# -------------------------------------------------------------------- model --

def load_vlm(name, device, adapter=None, lora=None, lora_vision=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(name)
    proc.tokenizer.padding_side = "left"          # the answer is always read at the last position
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    elif lora:
        from peft import LoraConfig, get_peft_model
        names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
                 and "lm_head" not in n and ("language_model" in n or (lora_vision and "visual" in n))]
        model = get_peft_model(model, LoraConfig(r=lora, lora_alpha=2 * lora, lora_dropout=0.05,
                                                 target_modules=names))
    tok = proc.tokenizer
    ids = [tok.encode(w, add_special_tokens=False) for w in ("no", "yes")]
    assert all(len(i) == 1 for i in ids), ids
    return model, proc, torch.tensor([i[0] for i in ids], device=device)


def encode(proc, items, device):
    texts = []
    for it in items:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[it.get("layout", "pair")][it["dir"]]}]}]
        texts.append(proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                              enable_thinking=False))
    enc = proc(text=texts, images=[it["image"] for it in items], return_tensors="pt", padding=True)
    return {k: v.to(device) for k, v in enc.items()}


def yes_logit(model, enc, yes_no):
    """log P(yes) - log P(no) for the answer's first token, from the last position only.

    The last layer's output is multiplied by the two answer words in float32: in bfloat16 the scores are so
    coarse that about one query in ten had several candidates tied for first."""
    last = {}
    head = model.get_output_embeddings()
    hook = head.register_forward_pre_hook(lambda module, inputs: last.__setitem__("x", inputs[0]))
    try:
        model(**enc, logits_to_keep=1)
    finally:
        hook.remove()
    with torch.autocast(yes_no.device.type, enabled=False):
        two = last["x"][:, -1].float() @ head.weight[yes_no].float().T          # [no, yes]
    return two[:, 1] - two[:, 0]


def top1(cands, truth, score):
    """1 if the best-scoring candidate is a true neighbour, else 0. Candidates tied for first share the credit, so a
    judge that cannot tell them apart gains nothing from the order the ranker put them in."""
    s = [score(c) for c in cands]
    best = max(s)
    return float(np.mean([c[0] in truth for c, v in zip(cands, s) if v == best]))


# ------------------------------------------------------------------ commands --

def cmd_mine(args):
    """Each training query's top wrong candidates under a vision ranker: hard negatives."""
    from shredbench.evaluate import load_run, model_vectors, score_matrix
    device = torch.device(args.device)
    model, _ = load_run(args.ranker, device)
    out = Path(args.hard or f"runs/hard_{args.config}.json")
    hard = {}
    for shape in ("flat", "curled"):
        picks = D.eval_picks(args.config, "train", args.pages // 2, seed=7 if shape == "flat" else 8)
        loader = torch.utils.data.DataLoader(D.EvalStream(args.config, shape, picks), batch_size=None,
                                             num_workers=args.workers)
        for page, _ in loader:
            vec = model_vectors(model, page.x, device)
            rec = hard.setdefault(page.page_id, {})
            for d in D.SPECS[args.config].dirs:
                S = score_matrix(vec, model.TERMS[d]).cpu()
                top = S.topk(min(6, S.shape[0] - 1), dim=1).indices
                rec[d] = {str(i): top[i].tolist() for i in range(S.shape[0])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(hard))
    print(f"hard negatives for {len(hard)} pages -> {out}")


def cmd_train(args):
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    model, proc, yes_no = load_vlm(args.model, device, lora=args.lora, lora_vision=args.lora_vision)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    hard = json.loads(Path(args.hard).read_text()) if args.hard else None
    shapes = tuple(args.shapes.split(","))
    stream = PairStream(args.config, "train", shapes, hard, seed=args.seed, layout=args.layout)
    loader = torch.utils.data.DataLoader(stream, batch_size=args.batch, num_workers=args.workers,
                                         collate_fn=lambda b: b, prefetch_factor=4, persistent_workers=True)
    val = list(_take(PairStream(args.config, "val", shapes, None, seed=99, layout=args.layout), args.val_pairs))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    log = open(out / "log.jsonl", "a")
    best, t0 = -1.0, time.time()
    model.train()
    for step, items in enumerate(loader, 1):
        f = min(1.0, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = args.lr * f
        enc = encode(proc, items, device)
        y = torch.tensor([it["label"] for it in items], device=device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = yes_logit(model, enc, yes_no)
        loss = F.binary_cross_entropy_with_logits(z, y)
        (loss / args.accum).backward()
        if step % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 20 == 0:
            rec = {"step": step, "loss": round(loss.item(), 4), "acc": float(((z > 0).float() == y).float().mean()),
                   "lr": opt.param_groups[0]["lr"], "s_per_step": round((time.time() - t0) / 20, 2)}
            if device.type == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
            t0 = time.time()
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        if step % args.val_every == 0 or step >= args.steps:
            acc = judge_accuracy(model, proc, yes_no, val, device, args.batch)
            rec = {"step": step, "val_acc": round(acc, 4)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            if acc > best:
                best = acc
                model.save_pretrained(out / "best")
            model.save_pretrained(out / "last")
            model.train()
        if step >= args.steps:
            break
    print(f"done; best val accuracy {best:.4f}")


def _take(it, n):
    for k, x in enumerate(it):
        if k >= n:
            return
        yield x


@torch.no_grad()
def judge_scores(model, proc, yes_no, items, device, batch):
    model.eval()
    out = []
    for k in range(0, len(items), batch):
        enc = encode(proc, items[k:k + batch], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(yes_logit(model, enc, yes_no).float().cpu())
    return torch.cat(out) if out else torch.zeros(0)


def judge_accuracy(model, proc, yes_no, items, device, batch):
    z = judge_scores(model, proc, yes_no, items, device, batch)
    y = torch.tensor([it["label"] for it in items], dtype=torch.float32)
    return float(((z > 0).float() == y).float().mean())


def cmd_rerank(args):
    """Top-K of a vision ranker, re-scored by the judge: top-1 before and after."""
    from shredbench.evaluate import load_run, model_vectors, score_matrix
    device = torch.device(args.device)
    ranker, _ = load_run(args.ranker, device)
    model, proc, yes_no = load_vlm(args.model, device, adapter=args.adapter)
    trained = Path(args.adapter).parent / "args.json"          # show the judge what it was trained on
    layout = json.loads(trained.read_text()).get("layout", "pair") if trained.exists() else "pair"
    picks = D.eval_picks(args.config, args.split, args.limit)
    loader = torch.utils.data.DataLoader(D.EvalStream(args.config, args.shape, picks, with_row=True),
                                         batch_size=None, num_workers=args.workers)
    stats = defaultdict(lambda: defaultdict(list))
    for page, row in loader:
        vec = model_vectors(ranker, page.x, device)
        view = row[1]                                 # the pieces as shown: flat or curled
        for d in D.SPECS[args.config].dirs:
            ij = page.pairs[d][0]
            if ij.numel() == 0:
                continue
            S = score_matrix(vec, ranker.TERMS[d]).cpu()
            truth = defaultdict(set)
            for a, b in ij.tolist():
                truth[a].add(b)
            items, owners = [], []
            for i, t in truth.items():
                top = S[i].topk(args.k).indices.tolist()
                for c in top:
                    items.append({"image": make_image(layout, D.decode(view["pieces"][i]), D.decode(view["pieces"][c]),
                                                      d, args.config, args.shape), "dir": d, "label": int(c in t),
                                  "layout": layout})
                    owners.append((i, c))
            z = judge_scores(model, proc, yes_no, items, device, args.batch)
            by_q = defaultdict(list)
            for (i, c), zz in zip(owners, z.tolist()):
                by_q[i].append((c, zz, float(S[i, c])))
            for i, cands in by_q.items():
                stats[d]["vision_top1"].append(cands[0][0] in truth[i])
                stats[d]["in_top_k"].append(any(c in truth[i] for c, _, _ in cands))
                stats[d]["judge_top1"].append(top1(cands, truth[i], lambda t: t[1]))
                stats[d]["blend_top1"].append(top1(cands, truth[i], lambda t: t[1] + args.alpha * t[2]))
                for al in ALPHAS:          # the blend's weight is chosen afterwards, on validation pages
                    stats[d][f"blend_top1@{al:g}"].append(top1(cands, truth[i], lambda t: t[1] + al * t[2]))
    res = {d: {k: float(np.mean(v)) for k, v in s.items()} | {"queries": len(s["vision_top1"])}
           for d, s in stats.items()}
    res |= {"config": args.config, "shape": args.shape, "split": args.split, "pages": len(picks), "k": args.k,
            "layout": layout}
    out = Path(args.out or Path(args.adapter).parent / f"rerank_{args.config}_{args.shape}_{args.split}.json")
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["mine", "train", "rerank"])
    ap.add_argument("--config", required=True, choices=list(D.SPECS))
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--ranker", help="vision model checkpoint (mine, rerank)")
    ap.add_argument("--hard", help="hard negatives JSON from `mine`")
    ap.add_argument("--pages", type=int, default=4000, help="training pages to mine")
    ap.add_argument("--adapter", help="LoRA adapter folder (rerank)")
    ap.add_argument("--out")
    ap.add_argument("--shapes", default="flat,curled")
    ap.add_argument("--shape", default="flat", choices=["flat", "curled"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--k", type=int, default=5, help="candidates re-ranked per query")
    ap.add_argument("--alpha", type=float, default=5.0, help="weight of the ranker's score in the blend")
    ap.add_argument("--lora", type=int, default=16)
    ap.add_argument("--lora-vision", action="store_true", help="also adapt the vision encoder")
    ap.add_argument("--layout", default="pair", choices=["pair", "seam"],
                    help="train: what the judge is shown (rerank reads it from the adapter's args.json)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-pairs", type=int, default=600)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for the main process")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from shredbench.models import cap_gpu_memory    # DOCSHRED_MAX_GPU_GB: share a GPU safely
    cap_gpu_memory(torch.device(args.device))
    {"mine": cmd_mine, "train": cmd_train, "rerank": cmd_rerank}[args.command](args)


if __name__ == "__main__":
    main()
