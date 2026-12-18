#!/usr/bin/env python3
"""Package make_questions.py's output as the Kaggle dataset the benchmark tasks read.

  python package_dataset.py BUILD_DIR OUT_DIR LICENSE_FILE

Images are flattened to <task>-qNN.png (Kaggle's uploader skips folders); questions.csv points at those names.
Also writes dataset-metadata.json with a description that includes the reference scores."""
import csv, json, shutil, sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

SLUG = "kishor1123/docshred-llm-questions"
NAMES = {"ranker": "Vision ranker that chose the wrong candidates (DINOv3-B; ConvNeXt V2-T for micro-cut)",
         "shred_jepa": "Shred-JEPA (23 M parameters)", "shred_jepa_long": "Shred-JEPA, trained longer",
         "vlm_judge_qwen35_2b": "Qwen3.5-2B fine-tuned as a judge (LoRA, same hours as Shred-JEPA)"}
TASKS = ["strip-flat", "strip-curled", "cross-flat", "cross-curled", "micro-flat", "micro-curled"]


def main():
    build, out, lic = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = list(csv.DictReader(open(build / "questions.csv")))
    for r in rows:
        flat = f"{r['qid']}.png"
        im = Image.open(build / r["image"])
        if max(im.size) > 2000:                     # as make_questions.fit: no side over 2,000 pixels
            f = 2000 / max(im.size)
            im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
            im.save(out / flat, optimize=True)
        else:
            shutil.copy2(build / r["image"], out / flat)
        r["image"], r["width"], r["height"] = flat, im.width, im.height
    with open(out / "questions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    shutil.copy2(build / "reference_scores.csv", out / "reference_scores.csv")
    shutil.copy2(lic, out / "LICENSE.txt")
    refs = list(csv.DictReader(open(build / "reference_scores.csv")))
    keys = [k for k in refs[0] if k not in ("task", "qid")]
    by = defaultdict(lambda: defaultdict(list))
    for r in refs:
        for k in keys:
            by[r["task"]][k].append(float(r[k]))
    head = "| Model | " + " | ".join(TASKS) + " |\n|---|" + "---|" * len(TASKS) + "\n"
    body = "".join(f"| {NAMES.get(k, k)} | " + " | ".join(f"{100 * sum(by[t][k]) / len(by[t][k]):.0f}%" for t in TASKS) + " |\n" for k in keys)
    body += "| Random guess | " + " | ".join("20%" for _ in TASKS) + " |\n"
    n = len(rows) // len(TASKS)
    desc = f"""**Can an AI model put a shredded page back together?** This dataset holds the questions of the DocShred benchmark on
[Kaggle Benchmarks](https://www.kaggle.com/benchmarks): {len(rows)} multiple-choice image questions, {n} for each of six tasks.

**Code, results and white paper:** [github.com/kishordgupta/docshred](https://github.com/kishordgupta/docshred) · **Cite:** [doi.org/10.13140/RG.2.2.13638.92482](https://doi.org/10.13140/RG.2.2.13638.92482)

## The question

Each image shows five cards, labelled A to E. On every card the left piece is the same piece of a shredded printed page and
the right piece is a candidate from the same page. Exactly one candidate was cut directly from the right-hand edge of the
left piece. The model must say which. The four wrong candidates are the pieces of that page that a trained vision model
scores highest, so they look plausible; a random guess is right 20% of the time.

| Task | Shredder | Pieces |
|---|---|---|
| strip-flat | strip-cut, 6 mm strips | flat; a 640-pixel window of each strip, at the same height on both |
| strip-curled | strip-cut | curled and twisted as they leave a shredder, seen from above |
| cross-flat | cross-cut, 4 x 40 mm | flat, enlarged 2.5 times |
| cross-curled | cross-cut | curled |
| micro-flat | micro-cut, 2 x 15 mm | flat, enlarged 5 times |
| micro-curled | micro-cut | curled |

A flat question and its curled twin use the same page, the same pieces and the same answer, so the cost of curl can be
measured question by question. The pages are test pages of [DocShred](https://huggingface.co/datasets/kishor1123/DocShred)
(on Kaggle: [docshred-strip](https://www.kaggle.com/datasets/kishor1123/docshred-strip) and its nine siblings), each
question from a different page.

## Files

| File | Contents |
|---|---|
| `questions.csv` | one row per question: `task`, `qid`, `image` (file name here), `answer` (A to E), `page_id` (DocShred page), `query_piece` and `candidates` (piece indices in that DocShred row, in the order A to E), `width`, `height` |
| `<qid>.png` | the question image |
| `reference_scores.csv` | per question, 1 if the model picked the right candidate (fair share when tied) |
| `LICENSE.txt` | CDLA-Permissive-1.0 |

## Reference scores

How DocShred's own models do on the same questions, choosing among the same five candidates:

{head}{body}
The ranker chose the wrong candidates, so its score shows how often the true piece still beats them. These numbers come
from `benchmark/make_questions.py` in the GitHub repository.

## How to cite

Gupta, K. D. (2026). *Shred-JEPA against a Vision-Language Model for Reassembling Shredded Documents*. White paper.
https://doi.org/10.13140/RG.2.2.13638.92482

The pages come from DocLayNet (Pfitzmann et al., KDD 2022, https://doi.org/10.1145/3534678.3539043); like DocLayNet, this
dataset is shared under CDLA-Permissive-1.0.
"""
    meta = {"title": "DocShred-LLM: which shred comes next?", "subtitle": f"{len(rows)} image questions testing whether AI models can reassemble shredded pages",
            "id": SLUG, "licenses": [{"name": "CDLA-Permissive-1.0"}], "description": desc,
            "keywords": ["image", "computer vision", "multiple choice"]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    print(len(rows), "questions ->", out, "| table:\n" + head + body)


if __name__ == "__main__":
    main()
