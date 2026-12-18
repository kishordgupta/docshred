#!/usr/bin/env python3
"""DocShred-LLM: multiple-choice questions for any image-reading model, plus reference scores of the DocShred models.

Each question takes one piece of a DocShred test page and shows it beside five candidates for its right-hand neighbour,
labelled A to E: the true neighbour and the four other pieces of the page that a trained vision ranker scores highest
(so the wrong answers are the hard ones). Every question exists flat and curled, with the same pieces and the same
answer, so the two versions of a task can be compared question by question.

  python make_questions.py OUT [--pages 25]     (from the train/ folder, with DOCSHRED_DATA set; needs a GPU for the judge)

Writes OUT/images/<task>/qNN.png, OUT/questions.csv and OUT/reference_scores.csv.
"""
import argparse, csv, json, random, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
from shredbench import data as D
from shredbench.evaluate import load_run, model_vectors, score_matrix

RANKER = {"strip": "strip_dinov3_b", "cross": "cross_dinov3_b", "micro": "micro_convnextv2_t"}
SCALE = {"strip": 1.0, "cross": 2.5, "micro": 5.0}      # flat pieces are enlarged so print is legible
STRIP_WINDOW = 640                                      # flat strips are 1,754 px long: show a window of them
MAX_PANEL_H = 640
LETTERS = "ABCDE"
BG = (250, 250, 250)             # around the cards
CARD = (200, 200, 200)           # behind each pair, so off-white paper stands out


def run_path(name):
    """A run's checkpoint here, or its published copy (python download.py model dinov3|convnextv2 <shredder>/<name>)."""
    p = Path(f"runs/{name}/best.pt")
    if p.exists():
        return str(p)
    repo = "docshred-convnextv2" if "convnextv2" in name else "docshred-dinov3"
    for root in (Path("models") / repo, Path.home() / "docshred/hf/export" / repo):
        q = root / name.split("_", 1)[0] / name.split("_", 1)[1]
        if q.exists():
            return str(q)
    raise FileNotFoundError(name)


def ink(im):
    a = np.asarray(im.convert("RGBA")).astype(float)
    paper = a[..., 3] > 200
    return float((a[..., :3].mean(-1)[paper] < 120).mean()) if paper.any() else 0.0


def edge_ink(im, side):
    """Share of dark pixels in the 6 px band along one side of the paper."""
    a = np.asarray(im.convert("RGBA")).astype(float)
    cols = np.where((a[..., 3] > 200).any(0))[0]
    if len(cols) == 0:
        return 0.0
    band = a[:, cols[-6:]] if side == "right" else a[:, cols[:6]]
    paper = band[..., 3] > 200
    return float((band[..., :3].mean(-1)[paper] < 120).mean()) if paper.any() else 0.0


def scaled(im, s):
    return im if s == 1 else im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def strip_window(q):
    """Rows of a flat strip pair to show: the 640-px window with the most print along the query's right edge."""
    a = np.asarray(q.convert("RGBA")).astype(float)
    dark = ((a[..., :3].mean(-1) < 120) & (a[..., 3] > 200))[:, -8:].sum(1)
    c = np.convolve(dark, np.ones(STRIP_WINDOW), "valid")
    y0 = int(c.argmax()) if len(c) else 0
    return y0, y0 + STRIP_WINDOW


def panel(q, c, config, shape):
    """The query piece on the left and one candidate on the right, touching (flat) or side by side (curled)."""
    if shape == "flat":
        if config == "strip":
            y0, y1 = strip_window(q)
            q, c = q.crop((0, y0, q.width, y1)), c.crop((0, y0, c.width, y1))      # past a short strip's end: transparent
        s = SCALE[config]
        q, c = scaled(q, s), scaled(c, s)
        gap = 2
    else:
        s = min(SCALE[config], MAX_PANEL_H / max(q.height, c.height))
        q, c = scaled(q, s), scaled(c, s)
        gap = 10
    h = max(q.height, c.height)
    out = Image.new("RGBA", (q.width + gap + c.width, h), CARD + (255,))
    top = shape == "flat" and config == "strip"
    out.alpha_composite(q, (0, 0 if top else (h - q.height) // 2))
    out.alpha_composite(c, (q.width + gap, 0 if top else (h - c.height) // 2))
    return out


def sheet(panels):
    """Five labelled cards in one image, one pair per card: a single row, or two rows when a row would be too wide."""
    font = ImageFont.load_default(size=30)
    gap, lab, m = 40, 44, 14                         # space between cards, label height, card margin
    cards = []
    for p in panels:
        c = Image.new("RGB", (p.width + 2 * m, p.height + 2 * m), CARD)
        c.paste(p.convert("RGB"), (m, m), p)
        cards.append(c)
    rows = [cards] if sum(c.width for c in cards) + gap * 6 <= 1800 else [cards[:3], cards[3:]]
    W = max(sum(c.width for c in r) + gap * (len(r) + 1) for r in rows)
    H = sum(max(c.height for c in r) + lab + gap for r in rows) + gap // 2
    out = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(out)
    y, k = gap // 2, 0
    for r in rows:
        x = gap
        for c in r:
            d.text((x + c.width // 2 - 9, y), LETTERS[k], fill=(20, 20, 20), font=font)
            out.paste(c, (x, y + lab))
            x += c.width + gap
            k += 1
        y += max(c.height for c in r) + lab + gap
    return fit(out)


def fit(im, side=2000):
    """Shrink an image whose longest side is over `side` pixels; models downscale big images anyway, less predictably."""
    f = side / max(im.size)
    return im if f >= 1 else im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)


def credit(scores, k_true):
    s = np.asarray(scores, float)
    top = np.flatnonzero(s == s.max())
    return float(k_true in top) / len(top)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--pages", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows, refs = [], []
    judge = None
    if not a.no_judge:
        import vlm_judge as V
        judge = V
        vlm, proc, yn = V.load_vlm("Qwen/Qwen3.5-2B", dev)
        from peft import PeftModel
        vlm = PeftModel.from_pretrained(vlm, f"runs/vlm_strip_q35_2b_hours/best", adapter_name="strip")
        for c in ("cross", "micro"):
            vlm.load_adapter(f"runs/vlm_{c}_q35_2b_hours/best", adapter_name=c)
    for config in ("strip", "cross", "micro"):
        rng = random.Random(f"{a.seed}-{config}")
        picks = D.eval_picks(config, "test", 400)
        rng.shuffle(picks)
        models = {k: load_run(run_path(v), dev)[0] for k, v in
                  (("ranker", RANKER[config]), ("shred_jepa", f"{config}_jepa_s_ft"), ("shred_jepa_long", f"{config}_jepa_s_ft_long"))}
        qs = []                                      # (pick, query index, candidate indices, answer index)
        for pick, (page, row) in zip(picks, D.EvalStream(config, "flat", picks, with_row=True)):   # one worker: picks stay in order
            if len(qs) >= a.pages:
                break
            P = row[1]["pieces"]
            truth = {}
            for i, j in page.pairs["right"][0].tolist():
                truth.setdefault(i, set()).add(j)
            S = score_matrix(model_vectors(models["ranker"], page.x, dev), models["ranker"].TERMS["right"]).cpu()
            ok = []
            for i, t in truth.items():
                qi = D.decode(P[i])
                if ink(qi) < 0.02 or edge_ink(qi, "right") < 0.01:
                    continue                         # a blank piece or blank edge has no evidence to match
                j = max(t, key=lambda j: edge_ink(D.decode(P[j]), "left"))
                if edge_ink(D.decode(P[j]), "left") < 0.01:
                    continue
                ok.append((i, j))
            if not ok:
                continue
            i, j = rng.choice(ok)
            wrong = [int(x) for x in S[i].argsort(descending=True).tolist() if x != i and x not in truth[i]][:4]
            cands = wrong + [j]
            rng.shuffle(cands)
            qs.append((pick, page.page_id, i, cands, cands.index(j)))
        want = {q[1]: q for q in qs}
        chosen = [q[0] for q in qs]
        for shape in ("flat", "curled"):
            task = f"{config}-{shape}"
            (out / "images" / task).mkdir(parents=True, exist_ok=True)
            n = 0
            for page, row in D.EvalStream(config, shape, chosen, with_row=True):
                _, _, i, cands, ans = want[page.page_id]
                P = row[1]["pieces"]
                q = D.decode(P[i])
                img = sheet([panel(q, D.decode(P[c]), config, shape) for c in cands])
                n += 1
                rel = f"images/{task}/q{n:02d}.png"
                img.save(out / rel, optimize=True)
                rows.append({"task": task, "qid": f"{task}-q{n:02d}", "image": rel, "answer": LETTERS[ans], "page_id": page.page_id,
                             "query_piece": i, "candidates": json.dumps(cands), "width": img.width, "height": img.height})
                ref = {"task": task, "qid": f"{task}-q{n:02d}"}
                for k, m in models.items():
                    S = score_matrix(model_vectors(m, page.x, dev), m.TERMS["right"]).cpu()
                    ref[k] = credit([float(S[i, c]) for c in cands], ans)
                if judge is not None:
                    vlm.set_adapter(config)
                    items = [{"image": judge.make_image("seam", q, D.decode(P[c]), "right", config, shape), "dir": "right", "layout": "seam"} for c in cands]
                    ref["vlm_judge_qwen35_2b"] = credit(judge.judge_scores(vlm, proc, yn, items, dev, 16).tolist(), ans)
                refs.append(ref)
            print(task, n, "questions", flush=True)
    with open(out / "questions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / "reference_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(refs[0])); w.writeheader(); w.writerows(refs)
    print("done", len(rows), "questions")


if __name__ == "__main__":
    main()
