# DocShred and Shred-JEPA

[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.13638.92482-blue)](https://doi.org/10.13140/RG.2.2.13638.92482)

**[Try it in your browser](https://kishordgupta.github.io/docshred/webdemo/)**: match the pieces of a sample page, or choose PNG
images of your own shredded pieces. The model (15.6 MB) runs on your device and your images are not uploaded.

Putting a shredded page back together comes down to one question asked many times: **which piece belongs next to
which?** This repository holds everything behind the white paper
**[Shred-JEPA against a Vision-Language Model for Reassembling Shredded Documents](paper/docshred-whitepaper.pdf)**
(DOI [10.13140/RG.2.2.13638.92482](https://doi.org/10.13140/RG.2.2.13638.92482), also on [ResearchGate](https://www.researchgate.net/publication/419488219_Shred-JEPA_against_a_Vision-Language_Model_for_Reassembling_Shredded_Documents)):

- **DocShred**, a 1.46 TB dataset: 80,863 real document pages (DocLayNet) printed on virtual A4 and cut by three
  simulated shredders, 6 mm strips, 4 x 40 mm cross-cut and 2 x 15 mm micro-cut, each also with every piece curled
  the way paper leaves a shredder. 434 million images, with the whole sheet and every piece's position as targets.
- **Shred-JEPA**, a 23.2 M-parameter joint-embedding predictive model that predicts the flat edges of a piece and of
  its neighbours, and the CNNs, DINOv3 vision transformers and Qwen3.5-2B VLM judge it is compared with.
- The code that made the data, trained and scored every model, and produced every number in the paper.

![One DocShred test page: the whole sheet, and neighbouring pieces of each shredder, flat and curled](paper/figures/fig1_samples.png)

## The main result

Given the **same training time** (4.4 to 6.2 hours) and the same five candidate neighbours per piece, Shred-JEPA
(23.2 M parameters) picks the true neighbour more often than a fine-tuned Qwen3.5-2B VLM (2,260 M parameters) in
**8 of 10 settings**, by up to 52 points. It ties on flat strips and is 0.9 points behind in one setting.

![Shred-JEPA against the VLM: top-1 on the same 200 test pages per setting](paper/figures/fig3_equal_hours.png)

What this does and does not show:

- The VLM cannot search a page by itself. With a vision model to propose its candidates, it beats the standard
  Shred-JEPA over whole pages; a longer-trained Shred-JEPA at similar total training time wins 5 settings and loses 4.
- Ordinary vision models trained the same way also match or beat the VLM alone in 9 of 10 settings, so the advantage
  belongs to compact, task-trained vision models in general, not to JEPA alone.
- Only Qwen3.5-2B was tested at equal time: no larger VLM and no text-only LLM.
- Hardware differed (A100 for some Shred-JEPA runs, shared H100s for the others and the VLMs); hours are wall-clock.

Every number, with 95% bootstrap ranges: [results/results.md](results/results.md).

## Benchmark for general AI models

The public Kaggle benchmark **[DocShred: Reassembling Shredded Pages](https://www.kaggle.com/benchmarks/kishor1123/docshred-reassembling-shredded-pages)**
asks large AI models the same question on 150 DocShred test pages: which of five pieces was cut next to this one?
So far Claude Sonnet 5.5 averages 54% (5 of 6 tasks) and Gemini 3.8 Flash 42%; on the same questions the longer-trained
Shred-JEPA scores 77%, and a random guess 20%. Code and results: [benchmark/](benchmark).

## Data and models

The data and trained models are on Hugging Face, with copies on Kaggle; nothing large is stored here.
**[DATA_AND_MODELS.md](DATA_AND_MODELS.md)** links every dataset configuration and every model folder, with sizes,
licences and test scores, and [`download.py`](download.py) fetches only what you name:

| What | Hugging Face | Kaggle |
|---|---|---|
| Dataset, 6 configurations, 1.46 TB | [kishor1123/DocShred](https://huggingface.co/datasets/kishor1123/DocShred) | [10 datasets](https://www.kaggle.com/kishor1123/datasets) |
| DINOv3 ViTs and Shred-JEPA (23 models) | [docshred-dinov3](https://huggingface.co/kishor1123/docshred-dinov3) | [docshred-dinov3](https://www.kaggle.com/models/kishor1123/docshred-dinov3) |
| ConvNeXt V2-T (7) | [docshred-convnextv2](https://huggingface.co/kishor1123/docshred-convnextv2) | [docshred-convnextv2](https://www.kaggle.com/models/kishor1123/docshred-convnextv2) |
| ResNet-50, EfficientNetV2-S (6) | [docshred-cnn](https://huggingface.co/kishor1123/docshred-cnn) | [docshred-cnn](https://www.kaggle.com/models/kishor1123/docshred-cnn) |
| Qwen3.5-2B LoRA judges (3) | [docshred-vlm-judge](https://huggingface.co/kishor1123/docshred-vlm-judge) | [docshred-vlm-judge](https://www.kaggle.com/models/kishor1123/docshred-vlm-judge) |

## Quick start

Score Shred-JEPA (long) on cross-cut test pages, flat and curled:

```bash
git clone https://github.com/kishordgupta/docshred && cd docshred
pip install huggingface_hub
python download.py data --configs cross cross_curled --splits test --files 1   # one file of each, about 0.6 GB
python download.py model dinov3 cross/jepa_s_ft_long

cd train && pip install -r requirements.txt                                     # plus torch 2.x for your GPU
export DOCSHRED_DATA=$PWD/../data
python -m shredbench.evaluate --run ../models/docshred-dinov3/cross/jepa_s_ft_long --config cross --shape flat --limit 40
```

Shred your own PDF or text (no GPU needed):

```bash
cd generator && pip install -r requirements.txt
python shred.py report.pdf --mode cross --curl natural --preview
```

`generator/shredder.html` does the same in a browser, with no install (for PDFs it loads pdf.js from a CDN).

## What is in this repository

| Folder | Contents |
|---|---|
| [`generator/`](generator) | `shred.py` (shred a PDF or text, flat or curled), `make_dataset.py` (built DocShred from DocLayNet), `shredder.html` (the shredder in a browser) |
| [`train/`](train) | `shredbench` (data loading, models, evaluation), training, scheduling, the VLM judge and the equal-time comparison; see [train/README.md](train/README.md) |
| [`results/`](results) | every test result, and the equal-time comparison as JSON |
| [`benchmark/`](benchmark) | the Kaggle benchmark for general AI models: the question builder, the six tasks, and a scheduler that runs them within Kaggle's daily quota |
| [`webdemo/`](webdemo) | the [web demo](https://kishordgupta.github.io/docshred/webdemo/): the 4-bit Shred-JEPA in the browser, in JavaScript, on sample test pages or your own PNG pieces |
| [`notebooks/`](notebooks) | the three Kaggle notebooks: load pages, rebuild them, run Shred-JEPA |
| [`paper/`](paper) | the white paper (PDF and LaTeX) and the scripts that draw its figures |

## Licences

- Code in this repository: [Apache-2.0](LICENSE).
- DocShred: [CDLA-Permissive-1.0](https://cdla.dev/permissive-1-0/), like DocLayNet, which it is derived from.
- Trained models: the licence of the weights each starts from: the DINOv3 License (DINOv3 ViTs and Shred-JEPA),
  CC-BY-NC-4.0 (ConvNeXt V2), Apache-2.0 (ResNet-50, EfficientNetV2-S and the Qwen3.5-2B adapters).

## Citation

Please cite the white paper: Gupta, K. D. (2026). *Shred-JEPA against a Vision-Language Model for Reassembling
Shredded Documents*. White paper. https://doi.org/10.13140/RG.2.2.13638.92482

```bibtex
@techreport{gupta2026shredjepa,
  title       = {Shred-JEPA against a Vision-Language Model for Reassembling Shredded Documents},
  author      = {Gupta, Kishor Datta},
  institution = {ResearchGate},
  type        = {White paper},
  year        = {2026},
  doi         = {10.13140/RG.2.2.13638.92482},
  url         = {https://doi.org/10.13140/RG.2.2.13638.92482}
}
```

Please also cite DocLayNet (Pfitzmann et al., KDD 2022) for the source pages; see [CITATION.cff](CITATION.cff).
