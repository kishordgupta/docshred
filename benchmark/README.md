# DocShred-LLM: can AI models reassemble a shredded page?

**[DocShred: Reassembling Shredded Pages](https://www.kaggle.com/benchmarks/kishor1123/docshred-reassembling-shredded-pages)**
is a public [Kaggle Benchmark](https://www.kaggle.com/benchmarks) built from DocShred. Each question shows one piece of a shredded
printed page next to five candidates, labelled A to E; exactly one was cut directly from the piece's right-hand edge. The
four wrong candidates are the pieces of that page that a trained vision model scores highest, so a random guess is right
20% of the time.

Six tasks, 25 questions each, every question from a different DocShred test page:

| Task on Kaggle | Shredder | Pieces |
|---|---|---|
| `docshred-strip-cut-flat` | strip-cut, 6 mm | flat; a 640-pixel window of each strip |
| `docshred-strip-cut-curled` | strip-cut | curled and twisted, seen from above |
| `docshred-cross-cut-flat` | cross-cut, 4 x 40 mm | flat, enlarged 2.5 times |
| `docshred-cross-cut-curled` | cross-cut | curled |
| `docshred-micro-cut-flat` | micro-cut, 2 x 15 mm | flat, enlarged 5 times |
| `docshred-micro-cut-curled` | micro-cut | curled |

A flat question and its curled twin use the same page, pieces and answer. Questions and images:
[kishor1123/docshred-llm-questions](https://www.kaggle.com/datasets/kishor1123/docshred-llm-questions).

## Files

| File | What it does |
|---|---|
| `make_questions.py` | builds the questions from DocShred test pages and scores DocShred's own models on them (run from `train/`) |
| `package_dataset.py` | turns that output into the Kaggle dataset (flat image names, metadata, description) |
| `task_template.py`, `make_tasks.py` | write the six task files in `tasks/` |
| `tasks/*.py` | the Kaggle Benchmark tasks (`kaggle_benchmarks`); the score is the share of questions answered correctly, with a 95% interval |
| `run_queue.py` | runs every task on a list of models, waiting for Kaggle's daily quota to refill when it runs low |

## Rebuilding and running

```bash
cd train
python ../benchmark/make_questions.py ../llm_bench --pages 25          # needs DocShred test files and the trained models
python ../benchmark/package_dataset.py ../llm_bench ../llm_questions LICENSE.txt
cd ../benchmark && python make_tasks.py
kaggle b t push docshred-strip-cut-flat -f tasks/docshred-strip-cut-flat.py -d kishor1123/docshred-llm-questions --wait
kaggle b t run docshred-strip-cut-flat -m gemini-3.8-flash
```

A local run (`python tasks/<task>.py`, after `kaggle b init`) reads the questions from the folder in `DOCSHRED_LLM_BENCH`.

## Reference scores

DocShred's own models on the same questions, choosing among the same five candidates (`reference_scores.csv` in the dataset):

| Model | strip flat | strip curled | cross flat | cross curled | micro flat | micro curled |
|---|---|---|---|---|---|---|
| Vision ranker that chose the wrong candidates | 100% | 56% | 68% | 52% | 68% | 60% |
| Shred-JEPA (23 M parameters) | 100% | 60% | 68% | 52% | 76% | 76% |
| Shred-JEPA, trained longer | 100% | 60% | 76% | 64% | 84% | 80% |
| Qwen3.5-2B fine-tuned as a judge | 100% | 20% | 44% | 44% | 60% | 36% |
| Random guess | 20% | 20% | 20% | 20% | 20% | 20% |

## Results so far

On 17 December 2026; the [leaderboard](https://www.kaggle.com/benchmarks/kishor1123/docshred-reassembling-shredded-pages)
has the current results.

| Model | strip flat | strip curled | cross flat | cross curled | micro flat | micro curled | average |
|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 100% | 52% | 44% | 44% | 32% | not yet run | 54% (5 tasks) |
| Gemini 3.8 Flash | 96% | 40% | 24% | 32% | 32% | 28% | 42% |

With 25 questions per task, a task's score is uncertain by up to about 20 points either way, and an average over all
six tasks by about 8.
