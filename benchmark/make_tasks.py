#!/usr/bin/env python3
"""Write the six Kaggle Benchmark task files (tasks/*.py) from task_template.py.   python make_tasks.py [--questions 25]"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUT = {"strip": ("strip-cut", "6 mm strips from a strip-cut shredder"),
       "cross": ("cross-cut", "4 x 40 mm particles from a cross-cut shredder"),
       "micro": ("micro-cut", "2 x 15 mm particles from a micro-cut shredder")}
SHAPE = {"flat": "lying flat", "curled": "curled and twisted the way paper leaves a shredder, seen from above"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=25)
    a = ap.parse_args()
    template = (HERE / "task_template.py").read_text()
    out = HERE / "tasks"
    out.mkdir(exist_ok=True)
    for config, (cut, pieces) in CUT.items():
        for shape, how in SHAPE.items():
            text = f"The pieces are {pieces}, {how}."
            if config == "strip" and shape == "flat":
                text += " Only a window of each long strip is shown, at the same height on both strips."
            elif shape == "flat":
                text += " They are enlarged."
            name = f"DocShred {cut} {shape}"
            desc = (f"Which of five pieces was cut from the right edge of a shredded piece? {a.questions} DocShred questions, "
                    f"{cut} {shape} pieces; chance 20%.")
            t = (template.replace("__TITLE__", f"{cut}, {shape} pieces").replace("__TASK__", f"{config}-{shape}")
                 .replace("__N__", str(a.questions)).replace("__PIECES__", text).replace("__NAME__", name)
                 .replace("__DESCRIPTION__", desc))
            assert "__" not in t.replace("__init__", ""), name
            slug = name.lower().replace(" ", "-")
            (out / f"{slug}.py").write_text(t)
            print(slug, len(desc))


if __name__ == "__main__":
    main()
