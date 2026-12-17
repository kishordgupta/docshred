# DocShred-Bench: training and evaluation

The code that trained and scored every model in [`results/results.md`](../results/results.md) and the
[white paper](../paper/docshred-whitepaper.pdf). Data and trained models: [`DATA_AND_MODELS.md`](../DATA_AND_MODELS.md).

```bash
pip install -r requirements.txt            # plus torch 2.x with CUDA for your GPU
export DOCSHRED_DATA=/path/to/data         # folders strip/, strip_curled/, cross/, ... (python ../download.py data ...)
python smoke_test.py                       # CPU-only checks of data, models, losses and evaluation
```

## The task

Every model learns one thing: **which piece is next to which**. For every piece of a page it scores every other piece
of that page as its right neighbour (all shredders) and as the piece below it (cross- and micro-cut). Neighbours come
from the dataset's labels; cross cuts are staggered between blade gaps, so a piece usually has two right neighbours and
either counts.

| Metric | Meaning |
|---|---|
| top-1, top-5, MRR | where the best true neighbour ranks among all other pieces of the page |
| top-1 (inked) | the same, for pieces where the piece or its neighbour carries print; blank margin pieces are often genuinely ambiguous |
| reassembly (strips) | the strip order that maximises the summed scores (asymmetric travelling-salesman path, LKH via `elkai`); share of correct neighbours in it, and share of perfectly reassembled pages |

A no-learning **pixel baseline** (print just inside facing cut edges, flat pieces only) sets the bar learned models
have to clear (`python -m shredbench.evaluate --pixel ...`).

## Inputs

Each piece is put in the middle of a fixed canvas on a grey background (random background and slight blur while
training). Canvases hold 99-100% of pieces; bigger ones are shrunk.

| Shredder | Scale | Flat canvas (h x w) | Curled canvas |
|---|---|---|---|
| strip | 0.5 (75 dpi) | 896 x 32 | 896 x 384 |
| cross | 1 (150 dpi) | 256 x 32 | 256 x 128 |
| micro | 2 (upsampled) | 192 x 64 | 224 x 96 |

## Models

All vision models map a piece to a few unit vectors; a pair's score is a dot product, so a page of 2,200 micro-cut
pieces is scored with one matrix product.

| Family | Models | How |
|---|---|---|
| CNN | ResNet-50 (A1), ConvNeXt V2-T (FCMAE, IN-22k), EfficientNetV2-S (IN-21k) | backbone feature map -> attention pooling with four learned side queries (left, right, top, bottom) and 2D positions -> 256-d side embeddings; right(i, j) = R_i . L_j, below(i, j) = B_i . T_j |
| ViT | DINOv3 ViT-S/16, ViT-B/16 | the same head on the patch tokens (any canvas size) |
| JEPA | **Shred-JEPA** (DINOv3 ViT-S/16 encoder) | see below |
| VLM | Qwen3.5-2B + LoRA | a judge: shown the cut between two pieces, answers whether the print continues across it; re-ranks a vision model's top 5 |

CNNs and ViTs are trained with multi-positive InfoNCE in both directions (i -> its neighbours, and j -> the pieces it
neighbours) against every other piece in the batch. A batch is whole pages (big pages subsampled around random pieces
and their neighbours), so most negatives are pieces of the same page: same font, same layout, the hard case.

### Shred-JEPA

Reassembly is "what should be next to me?". A JEPA answers that in latent space instead of pixels, which suits shreds:
the pixels of a neighbour are mostly unpredictable (only its edge relates to mine) and full of nuisance (lighting on
curled paper, fibres at the cut), while a latent of its edge region is predictable.

* **Context encoder** (ViT-S/16) sees a piece as it is: flat or curled.
* **Target encoder**, an EMA copy (momentum 0.996 -> 1), sees only **flat** pieces. A side's target is the mean of its
  layer-normed patch tokens over a band along that side.
* **Predictor** (6-layer transformer over the context tokens plus 8 query tokens) predicts the flat side latents of the
  piece itself (`self_L/R/T/B`) and of its neighbours (`nb_R`: the left band of the piece to my right, and so on).
  Loss: smooth-L1, plus a small variance/covariance term on the predictions against collapse (as in C-JEPA). No
  negatives, no pixel reconstruction.
* Because targets are always flat while the input may be curled, the predictor learns to see through the curl: `self_*`
  is a "flattening" of the piece in latent space.
* **Scoring is the JEPA energy**: right(i, j) = mean(nb_R(i) . self_L(j), self_R(i) . nb_L(j)).

It is used two ways: as a scorer on its own (`jepa_s`), and as initialisation for contrastive fine-tuning (`jepa_s_ft`,
compared with `dinov3_s`, which starts from DINOv3 directly). `jepa_s_ft` is the model called Shred-JEPA in the results.

## Training

```bash
python make_jobs.py                        # jobs.txt: 8 models x 3 shredders, each then scored on the test split
python scheduler.py jobs.txt --gpus 0,1,2,3
python report.py                           # results.md from every run's test results
```

Each run: 20,000 steps or 6 hours, a batch of about 24 M canvas pixels (whole pages), AdamW with cosine decay, the best
checkpoint by validation top-1, then the full test split (4,999 pages) flat and curled. The longer runs (`_long`)
continue a finished run for 40,000 more steps with `train.py --warm-start runs/<run>/last.pt`; `--shapes
flat,curled,curled` makes two thirds of the pages curled (`_long_c2`).

`calib.py` measures peak memory and step time on worst-case batches without data. On an A100 80 GB every model fits at
the default 24 M pixels (21-69 GB, 0.27-0.97 s a step). On a shared GPU, cap the memory of each process with
`DOCSHRED_MAX_GPU_GB` and use `--slice-pixels 4e6 --grad-ckpt`: a step then loads one page at a time and adds up
gradients until it holds the usual 24 M pixels (1.4-7.8 GB per model on an H100).

## VLM judge

```bash
python vlm_judge.py mine   --config cross --ranker runs/cross_dinov3_b/best.pt --pages 4000
python vlm_judge.py train  --config cross --model Qwen/Qwen3.5-2B --hard runs/hard_cross.json --layout seam --lora-vision --out runs/vlm_cross_q35_2b_seam
python vlm_judge.py rerank --config cross --shape curled --adapter runs/vlm_cross_q35_2b_seam/best --ranker runs/cross_dinov3_b/best.pt --limit 200
```

* **Use `--layout seam`.** The first judges used `pair`, which shows both whole pieces. Each pair became only 64-90
  tokens of 32 x 32 px; a strip pair was 2 tokens wide. The evidence (torn edges that interlock, strokes that continue)
  is 1-3 px wide, and those judges learned little. `seam` crops a band either side of the cut at native resolution,
  folds a long seam into side-by-side segments and enlarges it (`SEAM` in `vlm_judge.py`): 66-400 tokens per pair, all
  spent near the cut. Train it with `--lora-vision`, so the vision encoder learns edge detail too.
* `rerank` reads the layout from the adapter's `args.json` and records the blend (judge + alpha x ranker) at a grid of
  weights; `report.py` picks the weight on `--split val` results and applies it to the test results. Scores are
  computed in float32, and candidates tied for first share the credit.
* `vlm_judge.py` sets `USE_HUB_KERNELS=NO`, so transformers uses the installed flash-linear-attention.

## Shred-JEPA against the VLM after equal training hours

[`tools/vlm_equal_hours.py`](tools/vlm_equal_hours.py) continues each 4,000-step judge on near-misses mined from training
pages until its wall-clock hours equal Shred-JEPA's (pre-training plus fine-tuning), then scores Shred-JEPA, the judges
and the ranker on the same candidates of the same 200 test pages, with bootstrap intervals over pages:

```bash
python tools/vlm_equal_hours.py mine    --config cross
python tools/vlm_equal_hours.py train   --config cross
python tools/vlm_equal_hours.py compare --config cross --shape flat     # and --shape curled
python tools/vlm_equal_hours.py report
```

Results: [`results/results.md`](../results/results.md#shred-jepa-against-the-vlm-after-equal-training-hours-2026-12-17).
