# Shred-JEPA in the browser

One web page that matches the pieces of a shredded page on the visitor's own device, in JavaScript. It runs the 4-bit
Shred-JEPA (15.6 MB per shredder) with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), on the graphics chip
(WebGPU) or the processor (WebAssembly).

```bash
cd webdemo && python3 -m http.server 8000      # then open http://localhost:8000
```

It needs a web server (opening `index.html` as a file does not work) and an internet connection: the models come from
[kishor1123/docshred-dinov3](https://huggingface.co/kishor1123/docshred-dinov3) (`quantized/<shredder>/jepa_s_ft_long/onnx/int4.onnx`).
To run without that download, save them as `models/strip.onnx` and `models/cross.onnx` here.

- **Strip-cut:** the strips are put back in order from the model's scores.
- **Cross-cut:** each piece is shown at its true place, with its right-hand edge marked green if the model found its neighbour
  and red if not. The page does not solve the two-dimensional puzzle.

On a 16-core Apple Mac with WebGPU, a page of 37 flat strips takes 0.1 s and one of about 450 flat cross-cut pieces 0.4 s; on one
processor thread, 4 s and 16 s. On all 12 sample pages the scores are within 0.2 points of the same 4-bit model in PyTorch.

`pages/` holds three test pages, picked at random, as each shredder leaves them: every piece on the canvas the model expects
(`.webp`, lossless), with its true position and neighbours (`.json`). Only these pages can be tried; scans of real shreds would first
have to be cut into upright single pieces at 150 dpi.

The page takes its fonts, colours and controls from the public stylesheet of [Clark Atlanta University](https://www.cau.edu/), loaded from
the university's site. Models: built with DINOv3, [DINOv3 License](https://huggingface.co/kishor1123/docshred-dinov3/blob/main/LICENSE.md).
Pages: DocLayNet, CDLA-Permissive-1.0.
