# Shred-JEPA in the browser

**Open it: https://kishordgupta.github.io/docshred/webdemo/**

One web page that matches the pieces of a shredded page on the visitor's own device, in JavaScript. It runs the 4-bit
Shred-JEPA (15.6 MB per shredder) with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), on the graphics chip
(WebGPU) or the processor (WebAssembly).

```bash
python3 -m http.server 8000      # in the repository's top folder; then open http://localhost:8000/webdemo/
```

It needs a web server (opening `index.html` as a file does not work) and an internet connection: the models come from
[kishor1123/docshred-dinov3](https://huggingface.co/kishor1123/docshred-dinov3) (`quantized/<shredder>/jepa_s_ft_long/onnx/int4.onnx`).
To run without that download, save them as `webdemo/models/strip.onnx` and `webdemo/models/cross.onnx`.

- **Strip-cut:** the strips are put back in order from the model's scores.
- **Cross-cut:** each piece is shown at its true place, with its right-hand edge marked green if the model found its neighbour
  and red if not. The page does not solve the two-dimensional puzzle.

On a 16-core Apple Mac with WebGPU, a page of 37 flat strips takes 0.1 s and one of about 450 flat cross-cut pieces 0.4 s; on one
processor thread, 4 s and 16 s. On all 12 sample pages the scores are within 0.2 points of the same 4-bit model in PyTorch.

`pages/` holds three test pages, picked at random, as each shredder leaves them: every piece on the canvas the model expects
(`.webp`, lossless), with its true position and neighbours (`.json`).

**Own pieces.** Visitors can also choose or drop several PNG images of their own (up to 120 strips or 800 cross-cut pieces), one upright
piece per image with a transparent background, such as [`shredder.html`](../generator/shredder.html) and `shred.py` save them. The images are
read in the browser and are not uploaded. Strips are shown in the model's order; for cross-cut pieces the page shows the model's choice to the
right of and below each piece. The true order is not known, so no score is given.

- The resolution is worked out from the height of the pieces (an A4 page, or 40 mm); a field overrides it. Curled strips are taken to be 200 dpi.
- Images are scaled as in training (Pillow's bilinear filter). Flat strips wider than about 8 mm are shown to the model as their outer 6 mm on
  each side, because it learned on 6 mm strips.
- Tried with pieces from `shred.py` whose order is known: flat strips 6 to 21 mm wide, 188 of 189 joins right on 9 pages; flat cross-cut
  pieces, 85 to 86% of right-hand neighbours and 98 to 99% of the pieces below; one page of curled strips, 10 of 36 joins.
- Pictures cut by a program along perfectly straight lines do worse: 35 of 59 joins right on 4 pictures. The model relies partly on the marks a
  shredder leaves on the edges.

The page takes its fonts, colours and controls from the public stylesheet of [Clark Atlanta University](https://www.cau.edu/), loaded from
the university's site. Models: built with DINOv3, [DINOv3 License](https://huggingface.co/kishor1123/docshred-dinov3/blob/main/LICENSE.md).
Pages: DocLayNet, CDLA-Permissive-1.0.
