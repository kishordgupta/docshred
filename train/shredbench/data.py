"""Reading DocShred pages for training and evaluation.

A page becomes a set of piece images on fixed canvases (one size for flat pieces,
one for curled pieces, per shredder type) plus its neighbour relations, which come
from the flat pieces' labels (curled rows carry the same labels, piece for piece).
"""

import glob
import io
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageFilter

DATA = os.environ.get("DOCSHRED_DATA", os.path.expanduser("~/docshred/out/data"))
PPMM = 150 / 25.4          # dataset pixels per mm
MIN_OVERLAP_PX = 6         # 1 mm of shared edge makes two pieces neighbours
BG_EVAL = (128, 128, 128)  # pieces lie on plain grey at evaluation


def _raise_fd_limit():
    """Loader workers pass tensors as file descriptors; the usual soft limit of 1,024 runs out."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = hard if hard != resource.RLIM_INFINITY else 1 << 20
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, 1 << 20), hard))
    except (ImportError, ValueError, OSError):
        pass


_raise_fd_limit()


@dataclass(frozen=True)
class Spec:
    scale: float                 # dataset pixels -> model pixels
    flat: tuple                  # canvas (height, width) for flat pieces
    curled: tuple                # canvas for curled pieces
    dirs: tuple                  # neighbour relations scored for this shredder


# Canvases hold 99-100% of pieces at the given scale; larger ones are shrunk to fit.
SPECS = {
    "strip": Spec(0.5, (896, 32), (896, 384), ("right",)),          # 75 dpi: strips are 1,754 px long
    "cross": Spec(1.0, (256, 32), (256, 128), ("right", "below")),
    "micro": Spec(2.0, (192, 64), (224, 96), ("right", "below")),   # upsampled: 2 x 15 mm is tiny
}


def files(config, shape, split):
    name = config + ("_curled" if shape == "curled" else "")
    return sorted(glob.glob(f"{DATA}/{name}/{split}-*.parquet"))


# --------------------------------------------------------------- neighbours --

def neighbours(pieces):
    """True neighbour pairs from the flat labels.

    right: (i, j, overlap px) where j lies in the next blade gap and shares at least
           1 mm of i's right edge (cross cuts are staggered, so often two such j).
    below: (i, j, 1) where j is the next particle down in the same gap.
    """
    bycol = defaultdict(list)
    for i, p in enumerate(pieces):
        bycol[p["column"]].append(i)
    right, below = [], []
    for i, p in enumerate(pieces):
        top, bottom = p["y"], p["y"] + p["height"]
        for j in bycol.get(p["column"] + 1, ()):
            q = pieces[j]
            ov = min(bottom, q["y"] + q["height"]) - max(top, q["y"])
            if ov >= MIN_OVERLAP_PX:
                right.append((i, j, float(ov)))
        for j in bycol[p["column"]]:
            if pieces[j]["row"] == p["row"] + 1:
                below.append((i, j, 1.0))
    return {"right": right, "below": below}


# ------------------------------------------------------------------ canvases --

def _resize(img, w, h):
    # Premultiply so the transparent surround doesn't bleed grey into the edge.
    return img.convert("RGBa").resize((max(1, w), max(1, h)), Image.BILINEAR).convert("RGBA")


def to_canvas(img, scale, canvas, bg, blur=0.0):
    """Put one RGBA piece in the middle of a canvas. Returns HxWx3 uint8 and the piece box."""
    H, W = canvas
    w, h = img.size
    s = scale
    if w * s > W or h * s > H:                       # too big: shrink to fit, keep the shape
        s = min(W / w, H / h)
    if s != 1:
        img = _resize(img, round(w * s), round(h * s))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGB", (W, H), bg)
    x0, y0 = (W - img.width) // 2, (H - img.height) // 2
    out.paste(img, (x0, y0), img)
    return np.asarray(out), (x0, y0, x0 + img.width, y0 + img.height)


def has_ink(img):
    """Does a piece carry print (not just blank paper)? Dark pixels inside the paper."""
    a = np.asarray(img)
    lum = a[..., :3].mean(-1)
    return int(((lum < 140) & (a[..., 3] > 200)).sum()) >= 12


def decode(piece):
    im = Image.open(io.BytesIO(piece["image"]["bytes"]))
    return im.convert("RGBA")


@dataclass
class Page:
    page_id: str
    shape: str                   # "flat" or "curled": what `x` shows
    x: torch.Tensor              # N x 3 x H x W uint8, the pieces as the model sees them
    flat: torch.Tensor           # N x 3 x Hf x Wf uint8, the same pieces flat (JEPA targets), or None
    flat_box: torch.Tensor       # N x 4 (x0, y0, x1, y1) of each flat piece on its canvas
    ink: torch.Tensor            # N bool
    pairs: dict                  # direction -> LongTensor P x 2 (i, j), FloatTensor P weights


def make_page(flat_row, view_row, spec, shape, rng=None, with_flat=False, keep=None):
    """Build a Page. rng given: training augmentations. keep: indices of pieces to keep."""
    P = flat_row["pieces"]
    idx = list(range(len(P))) if keep is None else list(keep)
    nb = neighbours(P)
    if rng is not None:
        g = rng.randint(60, 200)
        bg = tuple(int(np.clip(g + rng.randint(-25, 25), 0, 255)) for _ in range(3))
        blur = rng.choice([0, 0, 0, 0.4, 0.7])
    else:
        bg, blur = BG_EVAL, 0.0
    canvas = spec.curled if shape == "curled" else spec.flat
    src = view_row["pieces"]
    need_ink = rng is None                  # only evaluation reports results by ink
    xs, fl, boxes, ink = [], [], [], []
    for i in idx:
        flat_img = decode(P[i]) if (with_flat or shape == "flat" or need_ink) else None
        img = flat_img if shape == "flat" else decode(src[i])
        arr, _ = to_canvas(img, spec.scale, canvas, bg, blur)
        xs.append(arr)
        if with_flat:
            farr, box = to_canvas(flat_img, spec.scale, spec.flat, BG_EVAL)
            fl.append(farr)
            boxes.append(box)
        ink.append(has_ink(flat_img) if need_ink else False)
    where = {i: k for k, i in enumerate(idx)}
    pairs = {}
    for d in spec.dirs:
        kept = [(where[i], where[j], w) for i, j, w in nb[d] if i in where and j in where]
        ij = torch.tensor([(a, b) for a, b, _ in kept], dtype=torch.long).reshape(-1, 2)
        pairs[d] = (ij, torch.tensor([w for *_, w in kept], dtype=torch.float32))
    to_t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).contiguous()
    return Page(flat_row["page_id"], shape, to_t(xs), to_t(fl) if with_flat else None,
                torch.tensor(boxes, dtype=torch.long) if with_flat else None,
                torch.tensor(ink), pairs)


def subsample(row, spec, rng, max_pieces):
    """Keep at most max_pieces of a big page: random anchors plus all their neighbours."""
    n = len(row["pieces"])
    if n <= max_pieces:
        return None
    nb = neighbours(row["pieces"])
    out = defaultdict(set)
    for d in spec.dirs:
        for i, j, _ in nb[d]:
            out[i].add(j)
            out[j].add(i)
    keep, order = set(), list(range(n))
    rng.shuffle(order)
    for i in order:
        group = {i} | out[i]
        if len(keep | group) > max_pieces:
            continue
        keep |= group
        if len(keep) >= max_pieces - 2:
            break
    return sorted(keep)


# ----------------------------------------------------------------- loading --

class PageStream(torch.utils.data.IterableDataset):
    """Training batches of whole (or subsampled) pages, endlessly, in random order.

    Each batch is one shape (flat or curled) and holds pages until `pixels` canvas pixels.
    """

    def __init__(self, config, split="train", shapes=("flat", "curled"), pixels=24e6,
                 max_pieces=512, with_flat=False, seed=0):
        self.config, self.spec, self.split = config, SPECS[config], split
        self.shapes, self.pixels, self.max_pieces = shapes, pixels, max_pieces
        self.with_flat, self.seed = with_flat, seed
        flat = files(config, "flat", split)
        self.groups = []                      # (flat file, curled file or None, row group)
        for f in flat:
            n = pq.ParquetFile(f).metadata.num_row_groups
            cf = f.replace(f"/{config}/", f"/{config}_curled/")
            self.groups += [(f, cf, g) for g in range(n)]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        groups = self.groups[wid::nw]
        spec = self.spec
        pending = {s: [] for s in self.shapes}
        used = {s: 0.0 for s in self.shapes}
        while True:
            rng.shuffle(groups)
            for f, cf, g in groups:
                flat_rows = pq.ParquetFile(f).read_row_group(g).to_pylist()
                need_curled = "curled" in self.shapes
                curled_rows = pq.ParquetFile(cf).read_row_group(g).to_pylist() if need_curled else None
                for k, frow in enumerate(flat_rows):
                    shape = rng.choice(self.shapes)
                    view = frow if shape == "flat" else curled_rows[k]
                    assert view["page_id"] == frow["page_id"]
                    keep = subsample(frow, spec, rng, self.max_pieces)
                    page = make_page(frow, view, spec, shape, rng, self.with_flat, keep)
                    canvas = spec.curled if shape == "curled" else spec.flat
                    pending[shape].append(page)
                    used[shape] += page.x.shape[0] * canvas[0] * canvas[1]
                    if used[shape] >= self.pixels:
                        yield pending[shape]
                        pending[shape], used[shape] = [], 0.0


def eval_picks(config, split="test", limit=None, seed=0):
    """(flat file, row group, row) of every page, or of a fixed random `limit` of them."""
    picks = []
    for f in files(config, "flat", split):
        md = pq.ParquetFile(f).metadata
        picks += [(f, g, k) for g in range(md.num_row_groups) for k in range(md.row_group(g).num_rows)]
    if limit and limit < len(picks):
        picks = sorted(random.Random(seed).sample(picks, limit))
    return picks


class EvalStream(torch.utils.data.IterableDataset):
    """Evaluation pages (no augmentation), split between loader workers.
    Yields (Page, None), or with_row: (Page, (flat row, row of the shape shown))."""

    def __init__(self, config, shape, picks, with_flat=False, with_row=False):
        self.config, self.spec, self.shape, self.picks = config, SPECS[config], shape, picks
        self.with_flat, self.with_row = with_flat, with_row

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        cache = {}
        for f, g, k in self.picks[wid::nw]:
            if (f, g) not in cache:
                cache.clear()
                fr = pq.ParquetFile(f).read_row_group(g).to_pylist()
                cf = f.replace(f"/{self.config}/", f"/{self.config}_curled/")
                cr = pq.ParquetFile(cf).read_row_group(g).to_pylist() if self.shape == "curled" else fr
                cache[(f, g)] = (fr, cr)
            fr, cr = cache[(f, g)]
            page = make_page(fr[k], cr[k], self.spec, self.shape, None, self.with_flat)
            yield page, ((fr[k], cr[k]) if self.with_row else None)


def collate(pages):
    """Concatenate pages; shift each page's pair indices; remember which page each piece is on."""
    x = torch.cat([p.x for p in pages])
    flat = torch.cat([p.flat for p in pages]) if pages[0].flat is not None else None
    box = torch.cat([p.flat_box for p in pages]) if pages[0].flat_box is not None else None
    ink = torch.cat([p.ink for p in pages])
    owner = torch.cat([torch.full((p.x.shape[0],), k, dtype=torch.long) for k, p in enumerate(pages)])
    pairs, off = defaultdict(lambda: ([], [])), 0
    for p in pages:
        for d, (ij, w) in p.pairs.items():
            pairs[d][0].append(ij + off)
            pairs[d][1].append(w)
        off += p.x.shape[0]
    pairs = {d: (torch.cat(a), torch.cat(b)) for d, (a, b) in pairs.items()}
    return {"x": x, "flat": flat, "box": box, "ink": ink, "owner": owner, "pairs": pairs,
            "shape": pages[0].shape}
