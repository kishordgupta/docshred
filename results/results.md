# DocShred-Bench results (test split)

Top-1: the share of pieces whose true neighbour scores highest among all pieces of the page. Reassembly (strips): share of correct neighbours in the solved order / share of perfect pages.


## strip

| Model | Family | flat right top-1 | flat right top-1 (inked) | flat reassembly | flat perfect pages | curled right top-1 | curled right top-1 (inked) | curled reassembly | curled perfect pages |
|---|---|---|---|---|---|---|---|---|---|
| pixel | no learning | 38.0 | 29.2 | 57.2 | 0.9 | – | – | – | – |
| resnet50 | CNN | 35.3 | 38.8 | 43.0 | 0.0 | 25.2 | 25.3 | 27.8 | 0.1 |
| convnextv2_t | CNN | 94.8 | 94.5 | 98.7 | 75.5 | 36.8 | 37.0 | 41.4 | 2.9 |
| convnextv2_t_long | CNN, +40k steps | 99.6 | 99.5 | 99.9 | 96.9 | 49.3 | 48.4 | 53.2 | 26.4 |
| convnextv2_t_long_c2 | CNN, +40k steps, 2/3 curled | 99.3 | 99.2 | 99.8 | 94.8 | 49.4 | 48.6 | 53.4 | 25.3 |
| effnetv2_s | CNN | 47.7 | 51.3 | 60.2 | 0.0 | 31.7 | 32.5 | 36.6 | 0.9 |
| dinov3_s | ViT | 99.6 | 99.6 | 99.2 | 70.9 | 31.3 | 30.7 | 35.0 | 1.5 |
| dinov3_s_long | ViT, +40k steps | 99.7 | 99.6 | 99.5 | 84.3 | 39.3 | 38.4 | 43.3 | 7.3 |
| dinov3_b | ViT | 99.9 | 99.9 | 99.7 | 88.4 | 34.9 | 35.0 | 39.0 | 1.9 |
| dinov3_b_long | ViT, +40k steps | 99.9 | 99.9 | 99.9 | 96.6 | 44.2 | 43.8 | 48.2 | 9.7 |
| dinov3_b_long_c2 | ViT, +40k steps, 2/3 curled | 99.8 | 99.8 | 99.8 | 94.7 | 44.6 | 44.2 | 48.7 | 12.1 |
| jepa_s | JEPA | 31.7 | 31.3 | 37.0 | 0.1 | 18.7 | 17.1 | 19.7 | 0.0 |
| jepa_s_ft | JEPA + fine-tune | 99.7 | 99.7 | 99.9 | 96.1 | 31.1 | 31.3 | 34.5 | 0.5 |
| jepa_s_ft_long | JEPA + fine-tune, +40k steps | 99.7 | 99.7 | 99.8 | 95.0 | 36.5 | 37.4 | 40.3 | 1.2 |
| dinov3_s_flat | ViT, flat only | 100.0 | 100.0 | 100.0 | 99.4 | 4.1 | 3.4 | 5.2 | 0.0 |

## cross

| Model | Family | flat right top-1 | flat below top-1 | flat right top-1 (inked) | flat below top-1 (inked) | curled right top-1 | curled below top-1 | curled right top-1 (inked) | curled below top-1 (inked) |
|---|---|---|---|---|---|---|---|---|---|
| pixel | no learning | – | 5.8 | – | 5.5 | – | – | – | – |
| resnet50 | CNN | 8.3 | 72.2 | 11.0 | 68.6 | 12.3 | 50.6 | 14.7 | 47.4 |
| convnextv2_t | CNN | 75.0 | 96.5 | 73.5 | 95.2 | 50.1 | 66.2 | 49.5 | 63.6 |
| convnextv2_t_long | CNN, +40k steps | 91.5 | 98.3 | 90.9 | 97.6 | 68.6 | 75.1 | 68.1 | 73.0 |
| effnetv2_s | CNN | 13.1 | 87.9 | 16.0 | 85.7 | 40.9 | 61.7 | 40.8 | 59.4 |
| dinov3_s | ViT | 74.3 | 95.4 | 72.6 | 93.6 | 38.3 | 55.7 | 38.0 | 52.7 |
| dinov3_b | ViT | 87.0 | 97.6 | 85.8 | 96.7 | 53.4 | 63.5 | 53.6 | 60.9 |
| dinov3_b_long | ViT, +40k steps | 95.8 | 98.9 | 95.6 | 98.4 | 69.8 | 72.4 | 69.9 | 70.4 |
| jepa_s | JEPA | 6.2 | 31.0 | 6.7 | 21.9 | 4.9 | 16.6 | 5.3 | 11.7 |
| jepa_s_ft | JEPA + fine-tune | 81.7 | 96.8 | 80.5 | 95.6 | 46.5 | 59.6 | 46.9 | 56.9 |
| jepa_s_ft_long | JEPA + fine-tune, +40k steps | 93.8 | 98.0 | 93.4 | 97.2 | 63.7 | 66.6 | 63.5 | 64.2 |
| dinov3_s_flat | ViT, flat only | 97.1 | 98.7 | 97.1 | 98.3 | 5.6 | 4.6 | 5.2 | 4.0 |

## micro

| Model | Family | flat right top-1 | flat below top-1 | flat right top-1 (inked) | flat below top-1 (inked) | curled right top-1 | curled below top-1 | curled right top-1 (inked) | curled below top-1 (inked) |
|---|---|---|---|---|---|---|---|---|---|
| pixel | no learning | – | 1.9 | – | 1.8 | – | – | – | – |
| resnet50 | CNN | 7.5 | 83.8 | 8.9 | 74.5 | 1.0 | 37.3 | 1.3 | 31.9 |
| convnextv2_t | CNN | 92.1 | 96.3 | 91.0 | 93.9 | 76.8 | 76.6 | 75.5 | 73.7 |
| convnextv2_t_long | CNN, +40k steps | 97.0 | 98.1 | 96.7 | 96.9 | 87.4 | 81.4 | 86.8 | 79.6 |
| effnetv2_s | CNN | 46.4 | 93.3 | 39.5 | 88.2 | 7.4 | 57.2 | 5.9 | 50.8 |
| dinov3_s | ViT | 78.8 | 94.7 | 76.2 | 91.2 | 53.1 | 69.9 | 52.5 | 65.6 |
| dinov3_b | ViT | 90.8 | 97.2 | 89.9 | 95.4 | 70.8 | 76.0 | 70.5 | 73.6 |
| dinov3_b_long | ViT, +40k steps | 96.6 | 98.6 | 96.3 | 97.6 | 84.9 | 80.8 | 84.7 | 79.6 |
| jepa_s | JEPA | 2.4 | 50.1 | 3.2 | 37.8 | 1.8 | 31.7 | 2.4 | 23.5 |
| jepa_s_ft | JEPA + fine-tune | 83.5 | 95.9 | 81.4 | 93.2 | 60.4 | 72.7 | 59.9 | 69.0 |
| jepa_s_ft_long | JEPA + fine-tune, +40k steps | 94.7 | 97.5 | 93.8 | 95.8 | 78.9 | 76.7 | 77.9 | 73.9 |
| dinov3_s_flat | ViT, flat only | 92.3 | 96.2 | 90.6 | 93.9 | 6.8 | 22.9 | 7.6 | 20.7 |

## Shred-JEPA against the VLM after equal training hours (2026-12-17)

The VLM judge (Qwen3.5-2B + LoRA, seam layout) was trained on until it had as many hours as Shred-JEPA: strip 4.4, cross 6.0,
micro 6.2. 200 test pages per row; all pieces for strip, 60 random pieces per page and direction for cross and micro. Top-1 in
percent. Ranges are 95% bootstrap intervals over pages. Ties count as a fair share.

- **Same five**: each model picks among the same five candidates, chosen by the vision ranker.
- **Whole page**: the model searches all pieces of the page. The VLM can't do this alone, so it is blended with its ranker.

| Cut | Pieces | Side | Same five: Shred-JEPA | Same five: VLM | Difference | VLM, 4,000 steps | Ranker | Page: Shred-JEPA | Page: Shred-JEPA long | Page: VLM + ranker | Long minus VLM + ranker |
|---|---|---|---|---|---|---|---|---|---|---|---|
| strip | flat | right | 99.7 | 99.8 | -0.4 to +0.0 | 99.2 | 99.7 | 99.6 | 99.6 | 100.0 | -0.6 to -0.1 |
| strip | curled | right | 31.7 | 29.5 | +0.2 to +4.2 | 27.1 | 34.4 | 30.0 | 36.0 | 39.2 | -4.9 to -1.6 |
| cross | flat | right | 86.3 | 39.3 | +45.5 to +48.4 | 37.1 | 87.1 | 82.3 | 93.6 | 87.1 | +5.9 to +7.1 |
| cross | flat | below | 97.4 | 98.3 | -1.2 to -0.5 | 93.0 | 97.7 | 97.1 | 98.2 | 99.2 | -1.4 to -0.7 |
| cross | curled | right | 50.6 | 23.4 | +24.5 to +29.8 | 22.6 | 52.4 | 45.9 | 62.2 | 52.4 | +8.9 to +10.6 |
| cross | curled | below | 60.9 | 56.9 | +3.3 to +4.7 | 47.9 | 62.6 | 58.8 | 65.8 | 63.8 | +1.4 to +2.6 |
| micro | flat | right | 90.8 | 38.4 | +50.9 to +53.9 | 34.4 | 92.2 | 83.2 | 94.7 | 92.2 | +2.0 to +3.1 |
| micro | flat | below | 96.9 | 95.9 | +0.7 to +1.5 | 77.6 | 96.3 | 95.9 | 97.5 | 97.8 | -0.6 to +0.0 |
| micro | curled | right | 70.9 | 29.8 | +39.1 to +43.2 | 28.1 | 76.0 | 59.4 | 78.1 | 76.1 | +1.3 to +2.7 |
| micro | curled | below | 74.2 | 64.5 | +8.9 to +10.5 | 47.5 | 75.4 | 71.6 | 75.5 | 76.1 | -1.2 to -0.1 |

- Same hours, same five candidates: Shred-JEPA is ahead in 8 of 10 rows, level on flat strips, and 0.9 points behind on flat cross-cut, below.
- The extra hours helped the VLM most on the piece below (cross flat 93.0 to 98.3, micro flat 77.6 to 95.9). On the right-hand piece it stays far behind (23 to 39%).
- Shred-JEPA long took 8.1 / 11.1 / 12.1 hours in all; the VLM with its ranker took 8.4 / 10.8 / 10.5. Over the whole page each is clearly ahead in some rows: Shred-JEPA long in 5, VLM + ranker in 4, and one (micro flat, below) is too close to call.
- Size: Shred-JEPA 23.2M parameters. VLM 2,260M, plus 87.5M (strip, cross) or 29.7M (micro) for the ranker.
- The plain vision rankers also match or beat the VLM alone in 9 of 10 rows, so this is not special to Shred-JEPA.
- Hardware differed: the strip and cross Shred-JEPA models were trained on A100 80 GB GPUs; micro and all VLMs on H100s shared with other jobs (each process capped at 14 GB). Hours are wall-clock.
- Only Qwen3.5-2B was tested this way. No larger VLM and no text-only LLM was.

Program: [`train/tools/vlm_equal_hours.py`](../train/tools/vlm_equal_hours.py); numbers: [`equal_hours_report.json`](equal_hours_report.json).

## VLM judge (re-ranking the top 5 of a vision model)

Blend: judge score + alpha x ranker score. Alpha is chosen on validation pages when the run has them (shown); otherwise it is the fixed default (5).

**Judge top-1 is too high in this table**: when the judge gave candidates the same score, the tie went to the ranker's first choice (fixed in `vlm_judge.py` on 2026-12-17, after these runs). The table above has fair numbers for the seam judges (column "VLM, 4,000 steps"). The `pair` and 4B runs here were early experiments; the `seam` layout replaced them.

| Run | Layout | Config | Shape | Direction | Pages | Vision top-1 | Judge top-1 | Blend top-1 | Alpha | True neighbour in top 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| vlm_cross_q35_2b | pair | cross | curled | right | 20 | 45.0 | 19.8 | 36.8 | 5 | 60.3 |
| vlm_cross_q35_2b | pair | cross | curled | below | 20 | 53.6 | 19.7 | 41.5 | 5 | 65.1 |
| vlm_cross_q35_2b | pair | cross | flat | right | 20 | 88.1 | 37.7 | 76.1 | 5 | 96.5 |
| vlm_cross_q35_2b | pair | cross | flat | below | 20 | 98.1 | 44.0 | 76.8 | 5 | 99.7 |
| vlm_cross_q35_2b_lv | pair | cross | curled | right | 20 | 45.0 | 23.2 | 37.3 | 5 | 60.3 |
| vlm_cross_q35_2b_lv | pair | cross | curled | below | 20 | 53.6 | 35.4 | 42.1 | 5 | 65.1 |
| vlm_cross_q35_2b_lv | pair | cross | flat | right | 20 | 88.1 | 46.1 | 76.8 | 5 | 96.5 |
| vlm_cross_q35_2b_lv | pair | cross | flat | below | 20 | 98.1 | 89.0 | 93.8 | 5 | 99.7 |
| vlm_cross_q35_2b_seam | seam | cross | curled | right | 20 | 45.0 | 23.6 | 44.9 | 100 | 60.3 |
| vlm_cross_q35_2b_seam | seam | cross | curled | below | 20 | 53.6 | 41.0 | 53.8 | 300 | 65.1 |
| vlm_cross_q35_2b_seam | seam | cross | flat | right | 20 | 88.1 | 43.3 | 88.2 | 1000 | 96.5 |
| vlm_cross_q35_2b_seam | seam | cross | flat | below | 20 | 98.1 | 93.1 | 98.7 | 100 | 99.7 |
| vlm_cross_q35_4b | pair | cross | curled | right | 20 | 45.0 | 20.6 | 36.1 | 5 | 60.3 |
| vlm_cross_q35_4b | pair | cross | curled | below | 20 | 53.6 | 21.1 | 39.4 | 5 | 65.1 |
| vlm_cross_q35_4b | pair | cross | flat | right | 20 | 88.1 | 38.4 | 73.7 | 5 | 96.5 |
| vlm_cross_q35_4b | pair | cross | flat | below | 20 | 98.1 | 51.5 | 77.3 | 5 | 99.7 |
| vlm_micro_q35_2b | pair | micro | curled | right | 20 | 72.1 | 29.3 | 61.4 | 5 | 84.3 |
| vlm_micro_q35_2b | pair | micro | curled | below | 20 | 67.9 | 23.1 | 53.6 | 5 | 78.2 |
| vlm_micro_q35_2b | pair | micro | flat | right | 20 | 92.2 | 38.7 | 81.0 | 5 | 98.4 |
| vlm_micro_q35_2b | pair | micro | flat | below | 20 | 96.6 | 38.4 | 78.1 | 5 | 99.3 |
| vlm_micro_q35_2b_seam | seam | micro | curled | right | 20 | 72.1 | 31.3 | 72.1 | 1000 | 84.3 |
| vlm_micro_q35_2b_seam | seam | micro | curled | below | 20 | 67.9 | 42.0 | 68.0 | 300 | 78.2 |
| vlm_micro_q35_2b_seam | seam | micro | flat | right | 20 | 92.2 | 43.2 | 92.2 | 1000 | 98.4 |
| vlm_micro_q35_2b_seam | seam | micro | flat | below | 20 | 96.6 | 77.7 | 96.8 | 300 | 99.3 |
| vlm_micro_q35_4b | pair | micro | curled | right | 20 | 72.1 | 31.2 | 62.6 | 5 | 84.3 |
| vlm_micro_q35_4b | pair | micro | curled | below | 20 | 67.9 | 22.0 | 53.4 | 5 | 78.2 |
| vlm_micro_q35_4b | pair | micro | flat | right | 20 | 92.2 | 40.9 | 81.8 | 5 | 98.4 |
| vlm_micro_q35_4b | pair | micro | flat | below | 20 | 96.6 | 38.9 | 72.4 | 5 | 99.3 |
| vlm_strip_q35_2b_b8 | pair | strip | curled | right | 200 | 34.4 | 23.8 | 30.3 | 5 | 70.2 |
| vlm_strip_q35_2b_b8 | pair | strip | flat | right | 200 | 99.7 | 87.6 | 98.2 | 5 | 100.0 |
| vlm_strip_q35_2b_seam | seam | strip | curled | right | 200 | 34.4 | 28.7 | 37.8 | 30 | 70.2 |
| vlm_strip_q35_2b_seam | seam | strip | flat | right | 200 | 99.7 | 99.3 | 100.0 | 30 | 100.0 |
| vlm_strip_q35_4b_b4 | pair | strip | curled | right | 200 | 34.4 | 28.2 | 33.2 | 5 | 70.2 |
| vlm_strip_q35_4b_b4 | pair | strip | flat | right | 200 | 99.7 | 91.1 | 98.3 | 5 | 100.0 |
