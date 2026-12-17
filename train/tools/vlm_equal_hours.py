"""Shred-JEPA against a VLM judge that trained for the same number of hours.

  mine     near-misses for training: a vision model's top wrong candidates, on whole row groups of training pages
  train    the seam judge of vlm_judge.py (Qwen3.5-2B, LoRA), continued from its first 4,000 steps until its total hours
           on the clock (start to last save, validation included) equal Shred-JEPA's. Every page has near-misses. The best
           version is the one that most often picks the true neighbour out of the ranker's five candidates on validation
           pages. (Started from scratch on near-misses, the cross judge gave every pair the same score and never learned.)
  compare  Shred-JEPA and the judges choose among the same five candidates of the same test pieces
  report   top-1 with 95% intervals (bootstrap over pages)

Run from ~/docshred/train:  python tools/vlm_equal_hours.py mine --config micro
"""
import argparse, json, math, random, sys, time, zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq

sys.path.insert(0, ".")
import vlm_judge as V
from shredbench import data as D
from shredbench.evaluate import load_run, model_vectors, score_matrix

RANKER = {"strip": "strip_dinov3_b", "cross": "cross_dinov3_b", "micro": "micro_convnextv2_t"}
# wall-clock hours of Shred-JEPA: its own 20,000 steps, then 20,000 steps of fine-tuning
HOURS = {"strip": 2.57 + 1.85, "cross": 3.37 + 2.65, "micro": 3.48 + 2.68}
EARLIER = {"strip": 1.42, "cross": 1.17, "micro": 1.08}      # hours of the 4,000-step judges that `train` continues
MINE = {"strip": 20000, "cross": 16000, "micro": 10000}
MODEL = "Qwen/Qwen3.5-2B"


def yes_logit(model, enc, yes_no):
    """As in vlm_judge, but in float32: bfloat16 answers are so coarse that 1 query in 10 had a tie for first."""
    h = {}
    head = model.get_output_embeddings()
    hook = head.register_forward_pre_hook(lambda m, a: h.__setitem__("x", a[0]))
    try: model(**enc, logits_to_keep=1)
    finally: hook.remove()
    with torch.autocast("cuda", enabled=False):
        two = h["x"][:, -1].float() @ head.weight[yes_no].float().T          # [no, yes]
    return two[:, 1] - two[:, 0]


V.yes_logit = yes_logit


def credit(scores, true):
    """Share of the top-scoring candidates that are true: 1 or 0, and a fair split when candidates tie for first."""
    s, t = np.asarray(scores, float), np.asarray(true, float)
    top = s == s.max(1, keepdims=True)
    return (top * t).sum(1) / top.sum(1)


def run_path(name):
    p = Path(f"runs/{name}/best.pt")
    return str(p if p.exists() else Path.home() / "docshred/kaggle/models/docshred-dinov3" / name.replace("_", "-"))


def truths(page, d):
    t = defaultdict(set)
    for a, b in page.pairs[d][0].tolist():
        t[a].add(b)
    return t


# -------------------------------------------------------------------- mine --
def mine(args):
    dev = torch.device("cuda:0"); c = args.config
    model, _ = load_run(run_path(RANKER[c]), dev)
    out = {}
    for split, n in (("train", args.pages or MINE[c]), ("val", args.val_pages)):
        rng = random.Random(11)
        seen = defaultdict(int)
        for f, g, k in D.eval_picks(c, split): seen[(f, g)] = max(seen[(f, g)], k + 1)
        groups = [(f, g, m) for (f, g), m in seen.items()]
        rng.shuffle(groups)
        kept, pages = [], 0
        for f, g, m in groups:
            if pages >= n: break
            kept.append((f, g, m)); pages += m
        out[split] = []
        for si, shape in enumerate(("flat", "curled")):
            part = sorted(kept[si::2]); picks = [(f, g, k) for f, g, m in part for k in range(m)]
            # EvalStream deals pages out one by one; deal out whole row groups instead so each is read once
            nw = args.workers; lanes = [[] for _ in range(nw)]
            for q, (f, g, m) in enumerate(part): lanes[q % nw] += [(f, g, k) for k in range(m)]
            L = max(map(len, lanes)); order = [lane[j] if j < len(lane) else None for j in range(L) for lane in lanes]
            loader = torch.utils.data.DataLoader(Lanes(c, shape, order), batch_size=None, num_workers=nw, prefetch_factor=4)
            t0 = time.time()
            for q, (page, pick) in enumerate(loader):
                vec = model_vectors(model, page.x, dev); rec = {}
                r = random.Random(zlib.crc32(page.page_id.encode()))
                for d in D.SPECS[c].dirs:
                    t = truths(page, d)
                    if not t: continue
                    S = score_matrix(vec, model.TERMS[d]); ii = sorted(r.sample(sorted(t), min(args.per_dir, len(t))))
                    top = S[ii].topk(min(8, S.shape[0] - 1), dim=1).indices.tolist()
                    rec[d] = [[i, sorted(t[i]), tp] for i, tp in zip(ii, top)]
                out[split].append({"pick": list(pick), "shape": shape, "q": rec})
                if q % 500 == 0: print(split, shape, q, "pages", round(time.time() - t0), "s", flush=True)
    Path(f"runs/near_{c}.json").write_text(json.dumps(out))
    print("near-misses:", {k: len(v) for k, v in out.items()}, "pages", flush=True)


class Lanes(D.EvalStream):
    """EvalStream that skips the padding of uneven lanes and says which page it read."""
    def __init__(self, config, shape, order): super().__init__(config, shape, order)

    def __iter__(self):
        info = torch.utils.data.get_worker_info(); mine_ = [p for p in self.picks[info.id::info.num_workers] if p]
        sub = D.EvalStream(self.config, self.shape, mine_); wi = torch.utils.data.get_worker_info
        torch.utils.data.get_worker_info = lambda: None            # this worker's pages are already its own
        try:
            for p, (page, _) in zip(mine_, sub): yield page, p
        finally: torch.utils.data.get_worker_info = wi


# ------------------------------------------------------------------- train --
class NearPairs(torch.utils.data.IterableDataset):
    """Yes/no pairs, half yes. Half of the no pairs are near-misses, half random pieces of the page (as in vlm_judge)."""
    def __init__(self, config, recs, per_page=4, seed=0):
        self.config, self.per_page, self.seed = config, per_page, seed
        by = defaultdict(list)
        for r in recs: by[(r["pick"][0], r["pick"][1], r["shape"])].append(r)
        self.groups = list(by.items())

    def __iter__(self):
        info = torch.utils.data.get_worker_info(); wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + wid); groups = self.groups[wid::nw]
        while True:
            rng.shuffle(groups)
            for (f, g, shape), recs in groups:
                rows = pq.ParquetFile(f if shape == "flat" else f.replace(f"/{self.config}/", f"/{self.config}_curled/")).read_row_group(g).to_pylist()
                for r in recs:
                    P = rows[r["pick"][2]]["pieces"]; dirs = [d for d in r["q"] if r["q"][d]]
                    for _ in range(self.per_page if dirs else 0):
                        d = rng.choice(dirs); i, t, top = rng.choice(r["q"][d])
                        if rng.random() < 0.5: label, j = 1, rng.choice(t)
                        else:
                            label, near = 0, [x for x in top[:6] if x not in t]
                            if not near or rng.random() < 0.5: near = [x for x in range(len(P)) if x != i and x not in t]
                            j = rng.choice(near)
                        yield {"image": V.make_image("seam", D.decode(P[i]), D.decode(P[j]), d, self.config, shape), "dir": d,
                               "label": label, "layout": "seam"}


def val_items(config, recs, n, seed=5):
    """n queries whose true neighbour is among the five candidates: 5 images each."""
    rng = random.Random(seed); recs = recs[:]; rng.shuffle(recs); out = []; k = 0
    while len(out) < n and k < 20 * len(recs):
        r = recs[k % len(recs)]; k += 1
        dirs = [d for d in r["q"] if r["q"][d]]
        if not dirs: continue
        d = rng.choice(dirs); i, t, top = rng.choice(r["q"][d]); top = top[:5]
        if not set(top) & set(t): continue
        f, g, kk = r["pick"]
        P = pq.ParquetFile(f if r["shape"] == "flat" else f.replace(f"/{config}/", f"/{config}_curled/")).read_row_group(g).to_pylist()[kk]["pieces"]
        out.append([{"image": V.make_image("seam", D.decode(P[i]), D.decode(P[j]), d, config, r["shape"]), "dir": d,
                     "label": int(j in t), "layout": "seam"} for j in top])
    return out


def train(args):
    t_start = time.time(); dev = torch.device("cuda:0"); c = args.config; hours = args.hours or HOURS[c] - EARLIER[c]
    out = Path(args.out or f"runs/vlm_{c}_q35_2b_hours"); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args) | {"hours": hours, "hours_before": EARLIER[c], "start": args.start or f"runs/vlm_{c}_q35_2b_seam/best", "model": MODEL, "layout": "seam", "lora": 16, "lora_vision": True}, indent=2))
    near = json.loads(Path(f"runs/near_{c}.json").read_text())
    torch.manual_seed(0)
    from peft import PeftModel
    model, proc, yn = V.load_vlm(MODEL, dev)
    model = PeftModel.from_pretrained(model, args.start or f"runs/vlm_{c}_q35_2b_seam/best", is_trainable=True)
    print("trainable parameters", sum(q.numel() for q in model.parameters() if q.requires_grad), flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    loader = torch.utils.data.DataLoader(NearPairs(c, near["train"]), batch_size=16, num_workers=args.workers, collate_fn=lambda b: b,
                                         prefetch_factor=4, persistent_workers=True)
    val = val_items(c, near["val"], args.val_queries); flat = [x for q in val for x in q]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0); log = open(out / "log.jsonl", "a")
    say = lambda r: (log.write(json.dumps(r) + "\n"), log.flush(), print(json.dumps(r), flush=True))
    best, t0, t_val, step = -1.0, time.time(), 60.0, 0
    el = lambda: time.time() - t_start
    lab = torch.tensor([[x["label"] for x in q] for q in val])
    s = V.judge_scores(model, proc, yn, flat, dev, 16).view(-1, 5); best = float(credit(s, lab).mean())
    say({"step": 0, "hours": round(el() / 3600, 3), "val_pick_of_5": round(best, 4), "spread": round(float(s.std(1).mean()), 3)}); model.save_pretrained(out / "best")
    model.train(); it = iter(loader); done = False; t0 = time.time()
    while not done:
        items = next(it); step += 1
        p = min(1.0, el() / (hours * 3600 - t_val))
        for g in opt.param_groups: g["lr"] = args.lr * min(1.0, step / 300) * 0.5 * (1 + math.cos(math.pi * p))
        enc = V.encode(proc, items, dev); y = torch.tensor([x["label"] for x in items], device=dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16): z = V.yes_logit(model, enc, yn)
        loss = F.binary_cross_entropy_with_logits(z, y); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            say({"step": step, "hours": round(el() / 3600, 3), "loss": round(loss.item(), 4), "acc": float(((z > 0).float() == y).float().mean()),
                 "lr": opt.param_groups[0]["lr"], "s_per_step": round((time.time() - t0) / 50, 2), "peak_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)}); t0 = time.time()
        done = el() >= hours * 3600 - t_val
        if step % args.val_every == 0 or done:
            tv = time.time(); s = V.judge_scores(model, proc, yn, flat, dev, 16).view(-1, 5)
            acc, spread = float(credit(s, lab).mean()), float(s.std(1).mean())
            say({"step": step, "hours": round(el() / 3600, 3), "val_pick_of_5": round(acc, 4), "spread": round(spread, 3)} | ({"COLLAPSED": True} if spread < 0.1 else {}))
            if acc > best: best = acc; model.save_pretrained(out / "best")
            model.save_pretrained(out / "last"); model.train(); t_val = time.time() - tv + 5; t0 = time.time()
    print(f"done: {step} steps in {el() / 3600:.2f} h; best validation pick of 5: {best:.4f}", flush=True)


# ----------------------------------------------------------------- compare --
def compare(args):
    dev = torch.device("cuda:0"); c, shape = args.config, args.shape
    names = {"ranker": RANKER[c], "jepa": f"{c}_jepa_s_ft", "jepa_long": f"{c}_jepa_s_ft_long"}
    M = {k: load_run(run_path(v), dev)[0] for k, v in names.items()}
    vlm, proc, yn = V.load_vlm(MODEL, dev, adapter=f"runs/vlm_{c}_q35_2b_seam/best")
    judges = {"vlm_short": "default"}
    if Path(args.adapter or f"runs/vlm_{c}_q35_2b_hours/best").exists():
        vlm.load_adapter(args.adapter or f"runs/vlm_{c}_q35_2b_hours/best", adapter_name="hours"); judges["vlm_hours"] = "hours"
    for split, n in (("val", args.val_pages or (100 if c == "strip" else 30)), ("test", args.pages)):
        rows = []; t0 = time.time()
        for q, (page, row) in enumerate(torch.utils.data.DataLoader(D.EvalStream(c, shape, D.eval_picks(c, split, n), with_row=True), batch_size=None, num_workers=4)):
            S = {k: {d: score_matrix(vec, m.TERMS[d]).cpu() for d in D.SPECS[c].dirs} for k, m in M.items() for vec in [model_vectors(m, page.x, dev)]}
            P = row[1]["pieces"]; r = random.Random(zlib.crc32(page.page_id.encode())); recs, items = [], []
            for d in D.SPECS[c].dirs:
                t = truths(page, d)
                if not t: continue
                for i in sorted(r.sample(sorted(t), min(args.per_dir or len(t), len(t)))):
                    top = S["ranker"][d][i].topk(5).indices.tolist()
                    recs.append({"page": page.page_id, "d": d, "i": i, "true": [int(x in t[i]) for x in top],
                                 **{k: [round(float(S[k][d][i][x]), 5) for x in top] for k in M}, "full": {k: int(int(S[k][d][i].argmax()) in t[i]) for k in M}})
                    items += [{"image": V.make_image("seam", D.decode(P[i]), D.decode(P[x]), d, c, shape), "dir": d, "label": 0, "layout": "seam"} for x in top]
            for k, a in judges.items():
                vlm.set_adapter(a); z = V.judge_scores(vlm, proc, yn, items, dev, 16).view(-1, 5).tolist()
                for rec, zz in zip(recs, z): rec[k] = [round(v, 6) for v in zz]
            rows += recs
            if q % 20 == 0: print(split, q, "pages", round(time.time() - t0), "s", flush=True)
        out = Path(f"runs/equal_hours{args.tag}"); out.mkdir(exist_ok=True)
        (out / f"{c}_{shape}_{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(split, len(rows), "pieces scored", flush=True)


# ------------------------------------------------------------------ report --
def report(args):
    rng = np.random.default_rng(0); res = []
    for c in ("strip", "cross", "micro"):
        for shape in ("flat", "curled"):
            f = Path(f"runs/equal_hours{args.tag}/{c}_{shape}_test.jsonl")
            if not f.exists(): print(c, shape, "not ready"); continue
            R = {s: [json.loads(l) for l in open(str(f).replace("_test", "_" + s))] for s in ("val", "test")}
            for d in D.SPECS[c].dirs:
                T, Va = ([x for x in R[s] if x["d"] == d] for s in ("test", "val"))
                hit = lambda X, s: credit(s(X), [x["true"] for x in X])
                pick = lambda k: (lambda X: np.array([x[k] for x in X]))
                H = {k: hit(T, pick(k)) for k in ("ranker", "jepa", "jepa_long", "vlm_short", "vlm_hours") if k in T[0]}
                for j in ("vlm_short", "vlm_hours"):
                    if j not in T[0]: continue
                    mix = lambda al: (lambda X: np.array([x[j] for x in X]) + al * np.array([x["ranker"] for x in X]))
                    al = max(V.ALPHAS, key=lambda a: hit(Va, mix(a)).mean()); H[j + "+ranker"] = hit(T, mix(al))
                for k in ("ranker", "jepa", "jepa_long"): H[k + " page"] = np.array([x["full"][k] for x in T], float)
                pages = sorted({x["page"] for x in T}); pi = {p: n for n, p in enumerate(pages)}; own = np.array([pi[x["page"]] for x in T])
                cnt = np.bincount(own, minlength=len(pages)); W = rng.multinomial(len(pages), np.ones(len(pages)) / len(pages), 4000)
                def ci(v): s = np.bincount(own, v, minlength=len(pages)); b = (W @ s) / (W @ cnt) * 100; return [round(float(x), 1) for x in np.percentile(b, [2.5, 97.5])]
                rec = {"config": c, "shape": shape, "dir": d, "pages": len(pages), "pieces": len(T), "true_in_5": round(100 * np.mean([max(x["true"]) for x in T]), 1),
                       **{k: round(100 * v.mean(), 1) for k, v in H.items()}}
                if "vlm_hours" in H:
                    rec["jepa - vlm_hours"] = ci(H["jepa"] - H["vlm_hours"]); rec["vlm_hours - vlm_short"] = ci(H["vlm_hours"] - H["vlm_short"])
                    rec["jepa page - (vlm_hours+ranker)"] = ci(H["jepa page"] - H["vlm_hours+ranker"])
                    rec["jepa_long page - (vlm_hours+ranker)"] = ci(H["jepa_long page"] - H["vlm_hours+ranker"])
                    rec["ranker - vlm_hours"] = ci(H["ranker"] - H["vlm_hours"])
                res.append(rec); print(json.dumps(rec))
    Path(f"runs/equal_hours{args.tag}/report.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["mine", "train", "compare", "report"])
    ap.add_argument("--config", choices=list(D.SPECS)); ap.add_argument("--shape", default="flat"); ap.add_argument("--out"); ap.add_argument("--adapter"); ap.add_argument("--start", help="train: the adapter to continue")
    ap.add_argument("--hours", type=float); ap.add_argument("--pages", type=int, default=0); ap.add_argument("--val-pages", type=int, default=0)
    ap.add_argument("--per-dir", type=int, default=24); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=1000); ap.add_argument("--val-queries", type=int, default=240); ap.add_argument("--tag", default="")
    a = ap.parse_args(); torch.set_num_threads(8)
    if a.command == "mine": a.val_pages = a.val_pages or 120
    if a.command == "compare": a.pages = a.pages or 200
    if a.command != "report":
        from shredbench.models import cap_gpu_memory
        cap_gpu_memory(torch.device("cuda:0"))
    {"mine": mine, "train": train, "compare": compare, "report": report}[a.command](a)
