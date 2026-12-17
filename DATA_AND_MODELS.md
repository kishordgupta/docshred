# Data and models

Nothing below is stored in this repository: the data (1.46 TB) and the trained models (about 7 GB) are on
[Hugging Face](https://huggingface.co/kishor1123), with copies on [Kaggle](https://www.kaggle.com/kishor1123). Every link opens the
files on Hugging Face. [`download.py`](download.py) fetches only the parts you name:

```bash
pip install huggingface_hub
python download.py list                                         # everything below, with sizes
python download.py data --configs cross cross_curled --splits test   # the cross-cut test pages, flat and curled
python download.py model dinov3 cross/jepa_s_ft_long                 # one model, with the code that loads it
```

## Dataset

[kishor1123/DocShred](https://huggingface.co/datasets/kishor1123/DocShred): 80,863 DocLayNet pages, each shredded three ways,
with the whole sheet as the target and every piece's position on it. Licence: CDLA-Permissive-1.0 (from DocLayNet).

| Configuration | Cut | Pieces | Files on Hugging Face | Size | Kaggle copy |
|---|---|---|---|---|---|
| `strip` | 6 mm strips (P-2) | flat | [data/strip](https://huggingface.co/datasets/kishor1123/DocShred/tree/main/data/strip) (809 Parquet files) | 177.7 GB | [docshred-strip](https://www.kaggle.com/datasets/kishor1123/docshred-strip) |
| `strip_curled` | 6 mm strips (P-2) | curled | [data/strip_curled](https://huggingface.co/datasets/kishor1123/DocShred/tree/main/data/strip_curled) (809 Parquet files) | 172.4 GB | [docshred-strip-curled](https://www.kaggle.com/datasets/kishor1123/docshred-strip-curled) |
| `cross` | 4 x 40 mm (P-4) | flat | [data/cross](https://huggingface.co/datasets/kishor1123/DocShred/tree/main/data/cross) (809 Parquet files) | 211.7 GB | [docshred-cross-1](https://www.kaggle.com/datasets/kishor1123/docshred-cross-1), [docshred-cross-2](https://www.kaggle.com/datasets/kishor1123/docshred-cross-2) |
| `cross_curled` | 4 x 40 mm (P-4) | curled | [data/cross_curled](https://huggingface.co/datasets/kishor1123/DocShred/tree/main/data/cross_curled) (809 Parquet files) | 238.8 GB | [docshred-cross-curled-1](https://www.kaggle.com/datasets/kishor1123/docshred-cross-curled-1), [docshred-cross-curled-2](https://www.kaggle.com/datasets/kishor1123/docshred-cross-curled-2) |
| `micro` | 2 x 15 mm (P-5) | flat | [data/micro](https://huggingface.co/datasets/kishor1123/DocShred/tree/main/data/micro) (809 Parquet files) | 295.8 GB | [docshred-micro-1](https://www.kaggle.com/datasets/kishor1123/docshred-micro-1), [docshred-micro-2](https://www.kaggle.com/datasets/kishor1123/docshred-micro-2) |
| `micro_curled` | 2 x 15 mm (P-5) | curled | [data/micro_curled](https://huggingface.co/datasets/kishor1123/DocShred/tree/main/data/micro_curled) (809 Parquet files) | 361.6 GB | [docshred-micro-curled-1](https://www.kaggle.com/datasets/kishor1123/docshred-micro-curled-1), [docshred-micro-curled-2](https://www.kaggle.com/datasets/kishor1123/docshred-micro-curled-2) |

Total 1.46 TB. Splits follow DocLayNet's: 69,375 / 6,489 / 4,999 pages (train / validation / test); file names
start with `train-`, `val-` and `test-`. A curled row is its flat row with the piece images replaced, so flat and curled files
can be read side by side. Loading code, field list and checks: the [dataset card](https://huggingface.co/datasets/kishor1123/DocShred).

## Models

Each folder holds one trained model (`model.safetensors`, `config.json`) and loads with the `shredbench` code in the same repository
(the same as [`train/shredbench`](train/shredbench)). Scores are top-1 on the full test split (4,999 pages), in percent: the share of
pieces whose true neighbour scores highest among all pieces of the page. Full tables: [results/results.md](results/results.md).

### [kishor1123/docshred-dinov3](https://huggingface.co/kishor1123/docshred-dinov3): DINOv3 ViTs and Shred-JEPA

Licence: [DINOv3 License](https://huggingface.co/kishor1123/docshred-dinov3/blob/main/LICENSE.md). Kaggle copy: [docshred-dinov3](https://www.kaggle.com/models/kishor1123/docshred-dinov3).

| Folder | Model | Size | Flat: right | Flat: below | Curled: right | Curled: below |
|---|---|---|---|---|---|---|
| [strip/dinov3_b](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/dinov3_b) | DINOv3 ViT-B/16 | 350 MB | 99.9 | – | 34.9 | – |
| [strip/dinov3_b_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/dinov3_b_long) | DINOv3 ViT-B/16, 40k more steps | 350 MB | 99.9 | – | 44.2 | – |
| [strip/dinov3_b_long_c2](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/dinov3_b_long_c2) | DINOv3 ViT-B/16, 40k more steps, 2/3 curled | 350 MB | 99.8 | – | 44.6 | – |
| [strip/dinov3_s](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/dinov3_s) | DINOv3 ViT-S/16 | 93 MB | 99.6 | – | 31.3 | – |
| [strip/dinov3_s_flat](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/dinov3_s_flat) | DINOv3 ViT-S/16, flat pieces only | 93 MB | 100.0 | – | 4.1 | – |
| [strip/dinov3_s_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/dinov3_s_long) | DINOv3 ViT-S/16, 40k more steps | 93 MB | 99.7 | – | 39.3 | – |
| [strip/jepa_s](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/jepa_s) | Shred-JEPA, self-supervised only | 217 MB | 31.7 | – | 18.7 | – |
| [strip/jepa_s_ft](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/jepa_s_ft) | **Shred-JEPA**, fine-tuned | 93 MB | 99.7 | – | 31.1 | – |
| [strip/jepa_s_ft_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/strip/jepa_s_ft_long) | **Shred-JEPA**, fine-tuned, 40k more steps | 93 MB | 99.7 | – | 36.5 | – |
| [cross/dinov3_b](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/dinov3_b) | DINOv3 ViT-B/16 | 350 MB | 87.0 | 97.6 | 53.4 | 63.5 |
| [cross/dinov3_b_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/dinov3_b_long) | DINOv3 ViT-B/16, 40k more steps | 350 MB | 95.8 | 98.9 | 69.8 | 72.4 |
| [cross/dinov3_s](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/dinov3_s) | DINOv3 ViT-S/16 | 93 MB | 74.3 | 95.4 | 38.3 | 55.7 |
| [cross/dinov3_s_flat](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/dinov3_s_flat) | DINOv3 ViT-S/16, flat pieces only | 93 MB | 97.1 | 98.7 | 5.6 | 4.6 |
| [cross/jepa_s](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/jepa_s) | Shred-JEPA, self-supervised only | 217 MB | 6.2 | 31.0 | 4.9 | 16.6 |
| [cross/jepa_s_ft](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/jepa_s_ft) | **Shred-JEPA**, fine-tuned | 93 MB | 81.7 | 96.8 | 46.5 | 59.6 |
| [cross/jepa_s_ft_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/cross/jepa_s_ft_long) | **Shred-JEPA**, fine-tuned, 40k more steps | 93 MB | 93.8 | 98.0 | 63.7 | 66.6 |
| [micro/dinov3_b](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/dinov3_b) | DINOv3 ViT-B/16 | 350 MB | 90.8 | 97.2 | 70.8 | 76.0 |
| [micro/dinov3_b_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/dinov3_b_long) | DINOv3 ViT-B/16, 40k more steps | 350 MB | 96.6 | 98.6 | 84.9 | 80.8 |
| [micro/dinov3_s](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/dinov3_s) | DINOv3 ViT-S/16 | 93 MB | 78.8 | 94.7 | 53.1 | 69.9 |
| [micro/dinov3_s_flat](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/dinov3_s_flat) | DINOv3 ViT-S/16, flat pieces only | 93 MB | 92.3 | 96.2 | 6.8 | 22.9 |
| [micro/jepa_s](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/jepa_s) | Shred-JEPA, self-supervised only | 217 MB | 2.4 | 50.1 | 1.8 | 31.7 |
| [micro/jepa_s_ft](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/jepa_s_ft) | **Shred-JEPA**, fine-tuned | 93 MB | 83.5 | 95.9 | 60.4 | 72.7 |
| [micro/jepa_s_ft_long](https://huggingface.co/kishor1123/docshred-dinov3/tree/main/micro/jepa_s_ft_long) | **Shred-JEPA**, fine-tuned, 40k more steps | 93 MB | 94.7 | 97.5 | 78.9 | 76.7 |

### [kishor1123/docshred-convnextv2](https://huggingface.co/kishor1123/docshred-convnextv2): ConvNeXt V2-T

Licence: CC-BY-NC-4.0 (non-commercial). Kaggle copy: [docshred-convnextv2](https://www.kaggle.com/models/kishor1123/docshred-convnextv2).

| Folder | Model | Size | Flat: right | Flat: below | Curled: right | Curled: below |
|---|---|---|---|---|---|---|
| [strip/convnextv2_t](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/strip/convnextv2_t) | ConvNeXt V2-T | 119 MB | 94.8 | – | 36.8 | – |
| [strip/convnextv2_t_long](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/strip/convnextv2_t_long) | ConvNeXt V2-T, 40k more steps | 119 MB | 99.6 | – | 49.3 | – |
| [strip/convnextv2_t_long_c2](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/strip/convnextv2_t_long_c2) | ConvNeXt V2-T, 40k more steps, 2/3 curled | 119 MB | 99.3 | – | 49.4 | – |
| [cross/convnextv2_t](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/cross/convnextv2_t) | ConvNeXt V2-T | 119 MB | 75.0 | 96.5 | 50.1 | 66.2 |
| [cross/convnextv2_t_long](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/cross/convnextv2_t_long) | ConvNeXt V2-T, 40k more steps | 119 MB | 91.5 | 98.3 | 68.6 | 75.1 |
| [micro/convnextv2_t](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/micro/convnextv2_t) | ConvNeXt V2-T | 119 MB | 92.1 | 96.3 | 76.8 | 76.6 |
| [micro/convnextv2_t_long](https://huggingface.co/kishor1123/docshred-convnextv2/tree/main/micro/convnextv2_t_long) | ConvNeXt V2-T, 40k more steps | 119 MB | 97.0 | 98.1 | 87.4 | 81.4 |

### [kishor1123/docshred-cnn](https://huggingface.co/kishor1123/docshred-cnn): ResNet-50 and EfficientNetV2-S baselines

Licence: Apache-2.0. Kaggle copy: [docshred-cnn](https://www.kaggle.com/models/kishor1123/docshred-cnn).

| Folder | Model | Size | Flat: right | Flat: below | Curled: right | Curled: below |
|---|---|---|---|---|---|---|
| [strip/effnetv2_s](https://huggingface.co/kishor1123/docshred-cnn/tree/main/strip/effnetv2_s) | EfficientNetV2-S | 90 MB | 47.7 | – | 31.7 | – |
| [strip/resnet50](https://huggingface.co/kishor1123/docshred-cnn/tree/main/strip/resnet50) | ResNet-50 | 104 MB | 35.3 | – | 25.2 | – |
| [cross/effnetv2_s](https://huggingface.co/kishor1123/docshred-cnn/tree/main/cross/effnetv2_s) | EfficientNetV2-S | 90 MB | 13.1 | 87.9 | 40.9 | 61.7 |
| [cross/resnet50](https://huggingface.co/kishor1123/docshred-cnn/tree/main/cross/resnet50) | ResNet-50 | 104 MB | 8.3 | 72.2 | 12.3 | 50.6 |
| [micro/effnetv2_s](https://huggingface.co/kishor1123/docshred-cnn/tree/main/micro/effnetv2_s) | EfficientNetV2-S | 90 MB | 46.4 | 93.3 | 7.4 | 57.2 |
| [micro/resnet50](https://huggingface.co/kishor1123/docshred-cnn/tree/main/micro/resnet50) | ResNet-50 | 104 MB | 7.5 | 83.8 | 1.0 | 37.3 |

### [kishor1123/docshred-vlm-judge](https://huggingface.co/kishor1123/docshred-vlm-judge): Qwen3.5-2B LoRA judges

Licence: Apache-2.0. Kaggle copy: [docshred-vlm-judge](https://www.kaggle.com/models/kishor1123/docshred-vlm-judge).

| Folder | Model | Size |
|---|---|---|
| [strip](https://huggingface.co/kishor1123/docshred-vlm-judge/tree/main/strip) | LoRA adapter of Qwen3.5-2B for strip-cut pieces (re-ranks a vision model's top 5) | 93 MB |
| [cross](https://huggingface.co/kishor1123/docshred-vlm-judge/tree/main/cross) | LoRA adapter of Qwen3.5-2B for cross-cut pieces (re-ranks a vision model's top 5) | 93 MB |
| [micro](https://huggingface.co/kishor1123/docshred-vlm-judge/tree/main/micro) | LoRA adapter of Qwen3.5-2B for micro-cut pieces (re-ranks a vision model's top 5) | 93 MB |

Scores of the judges, alone and blended with their ranker: [the model card](https://huggingface.co/kishor1123/docshred-vlm-judge) and
[results/results.md](results/results.md#shred-jepa-against-the-vlm-after-equal-training-hours-2026-12-17).

`jepa_s` folders hold the self-supervised Shred-JEPA (context encoder, target encoder and predictor) and score pairs with its
own predictions; `jepa_s_ft` and `jepa_s_ft_long` are that encoder after contrastive fine-tuning, the models compared with the VLM in
the [white paper](paper/docshred-whitepaper.pdf). The DINOv3 and ConvNeXt V2 models inherit the licences of the weights they start from.
