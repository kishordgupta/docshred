# %% [markdown]
# # DocShred: find the neighbouring piece (strip-cut, flat pieces)
#
# One piece of a shredded printed page is shown next to five candidates, labelled A to E. Exactly one candidate was cut
# directly from the right-hand edge of that piece. The model must say which. The wrong candidates are the four other
# pieces of the same page that a trained vision model finds most similar, so chance is 20%.
#
# 25 questions from the test pages of [DocShred](https://www.kaggle.com/datasets/kishor1123/docshred-strip) (real
# DocLayNet pages printed on virtual A4 and cut by a simulated shredder). Score: share answered correctly, with a 95%
# interval. Code and white paper: https://github.com/kishordgupta/docshred · Cite: https://doi.org/10.13140/RG.2.2.13638.92482

# %%
import glob
import math
import os
import re

import pandas as pd

import kaggle_benchmarks as kbench
from kaggle_benchmarks.content_types import images

TASK = "strip-flat"
found = glob.glob("/kaggle/input/**/questions.csv", recursive=True)
ROOT = os.environ.get("DOCSHRED_LLM_BENCH") or os.path.dirname(found[0])
questions = pd.read_csv(os.path.join(ROOT, "questions.csv"))
questions = questions[questions.task == TASK].reset_index(drop=True)[["qid", "image", "answer"]]

PROMPT = (
    "This image shows five candidate pairs, labelled A, B, C, D and E, each on its own grey card. In every pair the "
    "left piece is the same piece of a shredded printed page, and the right piece is a different candidate from the "
    "same page. The pieces are 6 mm strips from a strip-cut shredder, lying flat. Only a window of each long strip is shown, at the same height on both strips. Exactly one candidate was cut directly from the right-hand edge of the left piece, so the "
    "printed letters, lines and the torn paper edge continue across the cut between them. Which candidate is it? "
    "Think it through if you need to, then end your reply with a final line of the form 'Answer: X', where X is A, B, "
    "C, D or E."
)


def parse(reply: str):
    """The letter given as the answer: the last 'Answer: X', or a reply that is a single letter."""
    found = re.findall(r"answer\W{0,8}([A-E])\b", reply, re.IGNORECASE)
    if not found and re.fullmatch(r"\W*([A-E])\W*", reply.strip()):
        found = re.findall(r"[A-E]", reply.strip())
    return found[-1].upper() if found else None


# %%
@kbench.task(name="docshred-question", store_task=False)
def one_question(llm, qid: str, image: str, answer: str) -> dict:
    reply = llm.prompt(PROMPT, image=images.from_path(os.path.join(ROOT, image)))
    pick = parse(reply)
    return {"qid": qid, "answer": answer, "pick": pick, "correct": pick == answer}


@kbench.task(name="DocShred strip-cut flat", description="Which of five pieces was cut from the right edge of a shredded piece? 25 DocShred questions, strip-cut flat pieces; chance 20%.")
def find_the_neighbour(llm, questions) -> tuple[float, float]:
    with kbench.client.enable_cache():
        results = one_question.evaluate(
            llm=[llm],
            evaluation_data=questions,
            n_jobs=4,
            timeout=600,
            max_attempts=3,
            retry_delay=15,
            on_failure="continue",
            stop_condition=lambda runs: len(runs) == questions.shape[0],
        )
    done = results.completed_runs.as_dataframe()
    n = len(questions)
    if len(done) < n / 2:
        raise RuntimeError(f"only {len(done)} of {n} questions answered; does this model accept images?")
    correct = sum(bool(r.get("correct")) for r in done.result)     # unanswered questions count as wrong
    accuracy = correct / n
    return accuracy, 1.96 * math.sqrt(accuracy * (1 - accuracy) / n)


find_the_neighbour.run(kbench.llm, questions)
