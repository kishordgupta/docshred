#!/usr/bin/env python3
"""
shred.py: virtually shred a PDF (or plain text) the way a real paper shredder would.

Each PDF page is "printed" on an A4 sheet (210 x 297 mm), fed into a virtual
shredder at a slightly random angle, and cut into strips or particles that
curl like real paper (bent and twisted in 3D, lit from the upper left). Every
piece is saved as its own PNG (transparent around the paper), and
manifest.json records where each piece came from, so the result can also be
used as ground truth for reconstruction puzzles.

Text works too: it is first laid out as an A4 PDF (saved in the output
folder), then that PDF is shredded.

Examples
  python shred.py report.pdf                         strip-cut, 6 mm strips
  python shred.py report.pdf --mode cross            cross-cut, 4 x 40 mm
  python shred.py report.pdf --mode micro            micro-cut, 2 x 15 mm
  python shred.py report.pdf --width 5 --length 25   custom particle size
  python shred.py report.pdf --curl strong           tight curls (light, natural, strong; off = flat)
  python shred.py report.pdf --pages 1,3-4 --preview --shuffle --seed 7
  python shred.py notes.txt                          text file -> PDF -> shred
  python shred.py --text "Top secret\nBurn after reading" --font mono
  cat letter.txt | python shred.py --text -          text from stdin

Requires: pip install pymupdf pillow numpy
"""

import argparse
import html
import io
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz  # older PyMuPDF releases
    except ImportError:
        sys.exit("PyMuPDF is required: pip install pymupdf pillow numpy")

BICUBIC = Image.Resampling.BICUBIC
LANCZOS = Image.Resampling.LANCZOS

A4_MM = (210.0, 297.0)

# Cut sizes (width, length) in mm, modelled on common DIN 66399 levels.
MODES = {
    "strip": (6.0, None),  # P-2 strip-cut: full-length strips
    "cross": (4.0, 40.0),  # P-4 cross-cut particles
    "micro": (2.0, 15.0),  # P-5 micro-cut particles
}

PAPER = np.array([251.0, 250.0, 246.0], dtype=np.float32)  # slightly warm office paper
CROSS_SLANT_DEG = 8.0      # cross cuts are torn by hooked blades, never quite square
MIN_PIECE_MM2 = 1.0        # anything smaller is dust
PREVIEW_BG = (44, 46, 50)
FONTS = {"serif": "serif", "sans": "sans-serif", "mono": "monospace"}
TEXT_MARGIN_MM = 20.0
MAX_TEXT_PAGES = 1000


# ---------------------------------------------------------------- printing --

def text_to_pdf(text, font="serif", size=12.0):
    """Lay plain text out on A4 pages, keeping its line breaks and indents.

    MuPDF falls back to bundled Noto fonts for scripts such as Hindi, Chinese
    or Arabic, so those print too (emoji do not).
    """
    text = text.replace("\r\n", "\n").expandtabs(4)
    css = (f"body {{ font-family: {FONTS[font]}; font-size: {size}pt; "
           "line-height: 1.35; white-space: pre-wrap; }")
    story = fitz.Story(html="<body>" + html.escape(text) + "</body>", user_css=css)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    a4 = fitz.paper_rect("a4")
    m = TEXT_MARGIN_MM / 25.4 * 72
    area = a4 + (m, m, -m, -m)
    more, pages = True, 0
    while more:
        if pages >= MAX_TEXT_PAGES:
            sys.exit(f"The text needs more than {MAX_TEXT_PAGES} pages; split it up first")
        device = writer.begin_page(a4)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
        pages += 1
    writer.close()
    return buf.getvalue()


def render_a4(page, dpi):
    """Render a PDF page onto an A4 sheet, fit to page like a printer would."""
    W = round(A4_MM[0] / 25.4 * dpi)
    H = round(A4_MM[1] / 25.4 * dpi)
    r = page.rect
    landscape = r.width > r.height          # printers auto-rotate landscape pages
    tw, th = (H, W) if landscape else (W, H)
    zoom = min(tw / r.width, th / r.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if landscape:
        img = img.rotate(90, expand=True)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    sheet.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    return sheet


def print_on_paper(sheet, rng, fine_grain=1.0):
    """Multiply the page onto off-white paper with a faint grain; toner is never pure black.

    fine_grain scales the pixel-level noise; 0 keeps only the slow tone variation
    of the paper, which makes the images far smaller to store.
    """
    ink = np.asarray(sheet, dtype=np.float32) / 255.0
    h, w = ink.shape[:2]
    blotches = rng.normal(0, 1, (max(2, h // 12), max(2, w // 12))).astype(np.float32)
    blotches = np.asarray(Image.fromarray(blotches).resize((w, h), BICUBIC))
    grain = 1.6 * blotches
    if fine_grain:
        grain = grain + rng.normal(0, fine_grain, (h, w)).astype(np.float32)
    paper = PAPER + grain[..., None]
    return np.clip(paper * (0.06 + 0.94 * ink), 0, 255)


def feed(rgb, angle):
    """Rotate the sheet by the feed angle. Returns colour and paper-coverage arrays."""
    img = Image.fromarray(np.round(rgb).astype(np.uint8))
    mask = Image.new("L", img.size, 255)
    if angle:
        img = img.rotate(angle, BICUBIC, expand=True, fillcolor=tuple(int(v) for v in PAPER))
        mask = mask.rotate(angle, BICUBIC, expand=True, fillcolor=0)
    return np.asarray(img, dtype=np.float32), np.asarray(mask, dtype=np.float32) / 255.0


# --------------------------------------------------------------- shredding --

def cut_profile(n, rng, px_mm, slow_mm, rough_mm, grain_mm):
    """Offsets (px) along a cut line: a slow blade wobble plus fine fibre roughness."""
    t = np.arange(n, dtype=np.float32)
    slow = np.zeros(n, dtype=np.float32)
    if slow_mm:
        for _ in range(3):
            period = rng.uniform(30, 250) * px_mm
            slow += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
        slow *= slow_mm * px_mm / 2.0
    k = max(1, int(round(grain_mm * px_mm)))
    noise = rng.normal(0, 1, n + 64).astype(np.float32)
    rough = np.convolve(noise, np.ones(k, dtype=np.float32) / k, mode="same")[32:32 + n]
    sd = rough.std()
    rough = rough * (rough_mm * px_mm / sd) if sd > 1e-6 else np.zeros(n, dtype=np.float32)
    return slow + rough


def finish_edges(rgb, alpha, rng):
    """Cut edges show the white paper core and a few loose fibres."""
    a_img = Image.fromarray(np.round(alpha * 255).astype(np.uint8))
    inner = np.asarray(a_img.filter(ImageFilter.MinFilter(3)), dtype=np.float32) / 255.0
    edge = np.clip(alpha - inner, 0, 1)
    rgb = rgb + (PAPER - rgb) * (edge[..., None] * 0.45)
    alpha = alpha * (1 - edge * rng.uniform(0, 0.35, alpha.shape))
    out = np.dstack([rgb, alpha * 255])
    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8))


def shred(rgb, alpha, rng, px_mm, width_mm, length_mm):
    """Cut the fed sheet into pieces. Neighbouring pieces share their cut lines exactly."""
    H, W = alpha.shape
    w = width_mm * px_mm
    # Where the blades sit relative to the paper is random, so edge strips are partial.
    bounds = np.arange(rng.uniform(0, w) - w, W + w, w)
    cuts = [b + cut_profile(H, rng, px_mm, 0.15, 0.05, 0.5) for b in bounds]
    pieces = []

    def keep(a, x0, y0, col, row):
        area = float(a.sum()) / px_mm ** 2
        if area < MIN_PIECE_MM2:
            return
        ys = np.flatnonzero(a.max(axis=1) > 0.01)
        xs = np.flatnonzero(a.max(axis=0) > 0.01)
        ya, yb, xa, xb = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
        a = a[ya:yb, xa:xb]
        px = rgb[y0 + ya:y0 + yb, x0 + xa:x0 + xb]
        pieces.append({
            "image": finish_edges(px, a, rng),
            "x": int(x0 + xa), "y": int(y0 + ya),
            "col": col, "row": row, "area_mm2": round(area, 1),
        })

    for ci in range(len(cuts) - 1):
        left, right = cuts[ci], cuts[ci + 1]
        x0 = max(0, int(math.floor(left.min())))
        x1 = min(W, int(math.ceil(right.max())) + 1)
        if x1 <= x0 or alpha[:, x0:x1].max() <= 0:
            continue
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        # Anti-aliased coverage of each pixel between the two cut lines.
        col_cov = np.clip(xs + 1 - left[:, None], 0, 1) * np.clip(right[:, None] - xs, 0, 1)

        if length_mm is None:  # strip-cut: one full-length strip per blade gap
            keep(col_cov * alpha[:, x0:x1], x0, 0, ci, 0)
            continue

        # Cross-cut: torn, slightly slanted cross cuts, staggered between columns.
        L = length_mm * px_mm
        n = x1 - x0
        xc = (x0 + x1) / 2.0
        local_x = np.arange(x0, x1, dtype=np.float32) + 0.5 - xc
        rows = []
        for y in np.arange(rng.uniform(0, L) - L, H + L, L):
            slope = math.tan(math.radians(rng.uniform(-CROSS_SLANT_DEG, CROSS_SLANT_DEG)))
            rows.append(y + slope * local_x + cut_profile(n, rng, px_mm, 0, 0.10, 0.25))
        for ri in range(len(rows) - 1):
            top, bottom = rows[ri], rows[ri + 1]
            y0 = max(0, int(math.floor(top.min())))
            y1 = min(H, int(math.ceil(bottom.max())) + 1)
            if y1 <= y0:
                continue
            yy = np.arange(y0, y1, dtype=np.float32)[:, None]
            row_cov = np.clip(yy + 1 - top[None, :], 0, 1) * np.clip(bottom[None, :] - yy, 0, 1)
            keep(row_cov * col_cov[y0:y1] * alpha[y0:y1, x0:x1], x0, y0, ci, ri)

    if pieces:  # number columns and rows from 0
        c0 = min(p["col"] for p in pieces)
        r0 = min(p["row"] for p in pieces)
        for p in pieces:
            p["col"] -= c0
            p["row"] -= r0
    return pieces


# ----------------------------------------------------------------- curling --
#
# Shredded paper is never flat: the cutter rollers bend every piece along its
# length, and it twists a little, like a ribbon. Paper bends but doesn't
# stretch, so each piece is modelled as a ribbon of its true length that is
# bent and twisted in 3D, then drawn from above under a soft light from the
# upper left. Where it bends away it looks shorter and darker; where it turns
# over, its blank back shows, with the print faintly showing through.

CURL = {  # radius of the bend in mm, twist in degrees per mm, how much the bend wanders, creases per 100 mm
    "light":   {"radius": (110, 260), "twist": 0.06, "wobble": 0.35, "creases": 0.3},
    "natural": {"radius": (38, 95),   "twist": 0.22, "wobble": 0.5,  "creases": 0.7},
    "strong":  {"radius": (13, 32),   "twist": 0.5,  "wobble": 0.5,  "creases": 1.2},
}
LIGHT = np.array([-0.35, 0.45, 0.82]) / np.linalg.norm([-0.35, 0.45, 0.82])  # towards the lamp: x right, y up, z to you
AMBIENT = 0.42
BACK = np.array([243.0, 242.0, 239.0], dtype=np.float32)  # the blank back of a piece
STEP_MM = 0.35       # the ribbon is followed in steps this long,
SLICE_DEG = 3.0      # then drawn as flat slices that turn at most this much
SLICE_MAX_MM = 2.0   # and are at most this long
THICKNESS_MM = 0.1   # office paper; its cut edge shows where a piece is seen edge-on
LIFT_MM = 1.0        # pieces rest on other pieces, so even flat ones cast a little shadow
AFFINE = Image.Transform.AFFINE
BILINEAR = Image.Resampling.BILINEAR


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else a


def _turn(v, k, ang):
    """Rotate v about the unit axis k (Rodrigues)."""
    c, s = math.cos(ang), math.sin(ang)
    kv, d = _cross(k, v), _dot(k, v) * (1 - c)
    return tuple(v[i] * c + kv[i] * s + k[i] * d for i in range(3))


def bend(piece, px_mm, cfg, rng):
    """Bend and twist a piece (cfg None: leave it flat).

    Returns its flat slices in a resting pose that shows as much of the piece as
    it can to someone looking down at it, upright, with the end that was at the
    top of the page still at the top.
    """
    img = piece["image"]
    rgba = np.asarray(img, dtype=np.float32)
    H, W = rgba.shape[:2]
    n = max(1, math.ceil(H / (STEP_MM * px_mm))) if cfg else 1
    hs = H / n

    # Curvature (1/px) and twist (rad/px) along the piece.
    kappa, tau = np.zeros(n), np.zeros(n)
    if cfg:
        # Cross-cutters crumple short particles more than strips, so they curl tighter.
        tight = min(1.0, max(0.4, (H / px_mm / A4_MM[1]) ** 0.35))
        k0 = (1 if rng.random() < 0.8 else -1) / (rng.uniform(*cfg["radius"]) * tight * px_mm)
        twist = cfg["twist"] / tight
        s = (np.arange(n) + 0.5) * hs

        def wave(sd):
            f = 2 * np.pi / (rng.uniform(25, 150) * px_mm)
            return rng.normal(0, sd) * np.sin(f * s + rng.uniform(0, 2 * np.pi))

        kappa = k0 * (1 + wave(cfg["wobble"]) + wave(cfg["wobble"]))
        tau = (rng.normal(0, twist) + wave(twist) + wave(twist)) * np.pi / 180 / px_mm
        m = max(1, round(0.5 * px_mm / hs))
        for _ in range(int(cfg["creases"] * H / px_mm / 100 + rng.random())):  # sharp folds, about 0.5 mm wide
            i0 = int(rng.uniform(0, max(1, n - m)))
            kappa[i0:i0 + m] += math.radians(rng.normal(0, 20)) / (m * hs)

    # Walk along the ribbon: t runs down the piece, nn is the printed side's normal.
    t, nn, p = (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
    P, N, turned = [p], [nn], [0.0]
    for i in range(n):
        b = _cross(t, nn)
        om = tuple(tau[i] * t[j] + kappa[i] * b[j] for j in range(3))
        w = math.sqrt(_dot(om, om))
        t2, n2 = t, nn
        if w > 1e-12:
            k = (om[0] / w, om[1] / w, om[2] / w)
            t2, n2 = _turn(t, k, w * hs), _turn(nn, k, w * hs)
        p = tuple(p[j] + (t[j] + t2[j]) / 2 * hs for j in range(3))
        t = _unit(t2)
        d = _dot(n2, t)
        nn = _unit(tuple(n2[j] - t[j] * d for j in range(3)))
        P.append(p)
        N.append(nn)
        turned.append(turned[-1] + w * hs)
    P, N = np.array(P), np.array(N)

    # Join steps into flat slices that hardly turn.
    groups, j = [], 0
    for i in range(1, n + 1):
        if i == n or turned[i] - turned[j] >= math.radians(SLICE_DEG) or (i - j) * hs >= SLICE_MAX_MM * px_mm:
            groups.append((j, i))
            j = i
    ja, jb = np.array(groups).T
    va, vb = ja * hs, jb * hs
    centres = (P[ja] + P[jb]) / 2
    along = (P[jb] - P[ja]) / (vb - va)[:, None]           # one texture row, in 3D (shorter where bent)
    tu = along / np.linalg.norm(along, axis=1, keepdims=True)
    nv = N[ja] + N[jb]
    nv -= tu * (nv * tu).sum(1, keepdims=True)
    nv /= np.linalg.norm(nv, axis=1, keepdims=True)
    across = np.cross(nv, tu)

    # Where the paper is, across each slice's middle row.
    opaque = rgba[..., 3] >= 128
    has = opaque.any(axis=1)
    left = np.where(has, opaque.argmax(axis=1), W / 2)
    right = np.where(has, W - opaque[:, ::-1].argmax(axis=1), W / 2)
    mid = np.minimum(H - 1, ((va + vb) / 2).astype(int))
    uL, uR = left[mid].astype(float), right[mid].astype(float)

    # View it from the side it shows most of ...
    length = vb - va
    area = (uR - uL) * length
    M = (nv * area[:, None]).T @ nv
    z = np.array([0.03, 0.05, 1.0])
    z /= np.linalg.norm(z)
    for _ in range(60):
        m = M @ z
        if np.linalg.norm(m) < 1e-12:
            break
        z = m / np.linalg.norm(m)
    if z @ (nv * area[:, None]).sum(0) < 0:
        z = -z
    # ... and stand its longest direction upright.
    a = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(z, a)
    centre = (centres * length[:, None]).sum(0) / length.sum()
    du, dv = (centres - centre) @ a, (centres - centre) @ b
    saa, sbb, sab = (length * du * du).sum(), (length * dv * dv).sum(), (length * du * dv).sum()
    if (saa + sbb) / length.sum() > 1:
        th = 0.5 * math.atan2(2 * sab, saa - sbb)
        y = a * math.cos(th) + b * math.sin(th)
    else:  # flat or nearly: the piece's own direction
        y = -tu[0] - z * (-tu[0] @ z)
        y /= np.linalg.norm(y)
    if centres[0] @ y < centres[-1] @ y - 1e-9 or (len(groups) == 1 and y[1] < 0):
        y = -y
    pose = np.array([np.cross(y, z), y, z])

    return {
        "W": W, "H": H, "image": img, "rgb": rgba[..., :3], "alpha": rgba[..., 3],
        "c": (centres - centre) @ pose.T, "t": along @ pose.T, "r": across @ pose.T, "n": nv @ pose.T,
        "va": va, "vb": vb, "uL": uL, "uR": uR,
    }


def _over(out, patch, x, y):
    """Composite a premultiplied RGBa patch onto the float canvas at (x, y)."""
    h, w = out.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + patch.width), min(h, y + patch.height)
    if x1 <= x0 or y1 <= y0:
        return
    src = np.asarray(patch, dtype=np.float32)[y0 - y:y1 - y, x0 - x:x1 - x]
    dst = out[y0:y1, x0:x1]
    dst *= 1 - src[..., 3:4] / 255
    dst += src


def _mapped(src, size, origin, ax, ay, at):
    """Pillow's AFFINE maps output to input: invert canvas = origin + i * ax + j * ay (src pixel i, j)."""
    det = ax[0] * ay[1] - ay[0] * ax[1]
    dx, dy = at[0] - origin[0], at[1] - origin[1]
    coeffs = (ay[1] / det, -ay[0] / det, (ay[1] * dx - ay[0] * dy) / det,
              -ax[1] / det, ax[0] / det, (-ax[1] * dx + ax[0] * dy) / det)
    return src.transform(size, AFFINE, coeffs, resample=BILINEAR)


def draw_bent(shape, px_mm, scale=1.0, angle=0.0, face_down=False, shadow=False):
    """Draw a bent piece as seen from above.

    `scale` output px per piece px, turned `angle` radians about the vertical,
    maybe face down. Returns the RGBA image and where its top-left corner is,
    relative to the middle of the piece; with `shadow`, also the (unblurred)
    shadow the piece casts on whatever it lies on, as an L mask and its corner.
    """
    W, H = shape["W"], shape["H"]
    f = -1.0 if face_down else 1.0
    ca, sa = math.cos(angle), math.sin(angle)

    def turned(v):  # flip over, then turn about the vertical
        x, y = v[:, 0] * f, v[:, 1]
        return np.stack([x * ca - y * sa, x * sa + y * ca, v[:, 2] * f], axis=1)

    c3, t3, r3, nrm = (turned(shape[k]) for k in ("c", "t", "r", "n"))
    to_image = np.array([scale, -scale])                   # image y runs down
    c, t, r = c3[:, :2] * to_image, t3[:, :2] * to_image, r3[:, :2] * to_image
    height = c3[:, 2]                                      # in piece px, like the slice sizes
    va, vb, uL, uR = shape["va"], shape["vb"], shape["uL"], shape["uR"]
    vm = (va + vb) / 2
    facing = nrm[:, 2]
    lit = np.clip(nrm * np.where(facing < 0, -1, 1)[:, None] @ LIGHT, 0, None)
    light = np.clip((AMBIENT + (1 - AMBIENT) * lit) / (AMBIENT + (1 - AMBIENT) * LIGHT[2]), 0.3, 1.12)

    # Each slice reaches about a screen pixel into its neighbours, so no gaps show between them.
    ov = max(0.5, 0.9 / scale)
    reach = np.minimum(3 * (vb - va), np.maximum(ov, 0.9 / np.maximum(1e-6, np.hypot(t[:, 0], t[:, 1]))))
    thick = max(0.7, THICKNESS_MM * px_mm * scale)
    half = (vb - va) / 2 + reach
    ex = np.abs(r[:, 0]) * W / 2 + np.abs(t[:, 0]) * half
    ey = np.abs(r[:, 1]) * W / 2 + np.abs(t[:, 1]) * half
    pad = 2 + thick
    x0, y0 = math.floor((c[:, 0] - ex).min() - pad), math.floor((c[:, 1] - ey).min() - pad)
    w, h = math.ceil((c[:, 0] + ex).max() + pad) - x0, math.ceil((c[:, 1] + ey).max() + pad) - y0

    # Light each row of the piece by the slice it lies in, blending smoothly between slices.
    need_back = bool((facing < 0).any())
    if need_back or np.abs(light - 1).max() > 0.004:
        row = np.interp(np.arange(H) + 0.5, vm, light)[:, None, None].astype(np.float32)
        a = shape["alpha"][..., None] / 255

        def premul(rgb):
            return Image.frombytes("RGBa", (W, H), np.dstack(
                [np.clip(rgb * row * a, 0, 255), shape["alpha"]]).round().astype(np.uint8).tobytes())

        front = premul(shape["rgb"])
        back = premul(BACK * 0.94 + shape["rgb"] * 0.06) if need_back else None
    else:
        front, back = shape["image"].convert("RGBa"), None

    out = np.zeros((h, w, 4), dtype=np.float32)
    for i in np.argsort(height, kind="stable"):            # lowest first
        rx, ry, tx, ty = r[i, 0], r[i, 1], t[i, 0], t[i, 1]
        origin = (c[i, 0] - x0 - W / 2 * rx - vm[i] * tx, c[i, 1] - y0 - W / 2 * ry - vm[i] * ty)
        a0, b0 = max(0.0, va[i] - reach[i]), min(float(H), vb[i] + reach[i])
        if abs(facing[i]) < 0.4 and uR[i] > uL[i]:         # nearly edge-on: the cut edges of the paper show
            n2 = np.array([nrm[i, 0], -nrm[i, 1]])
            if np.hypot(*n2) > 0.3:
                n2 = n2 / np.hypot(*n2) * (thick + 1)
                g = [min(255.0, v * 0.8 * light[i]) for v in PAPER]
                edge = Image.frombytes("RGBa", (4, 1), bytes(   # a soft-sided line, premultiplied
                    round(v) for k in (64, 255, 255, 64) for v in (*(q * k / 255 for q in g), k)))
                for u in (uL[i], uR[i]):
                    start = (origin[0] + u * rx + a0 * tx - n2[0] / 2, origin[1] + u * ry + a0 * ty - n2[1] / 2)
                    along_ = (tx * (b0 - a0), ty * (b0 - a0))
                    if abs(n2[0] / 4 * along_[1] - along_[0] * n2[1] / 4) < 1e-6:
                        continue
                    xs = [start[0], start[0] + n2[0], start[0] + along_[0], start[0] + n2[0] + along_[0]]
                    ys = [start[1], start[1] + n2[1], start[1] + along_[1], start[1] + n2[1] + along_[1]]
                    bx, by = math.floor(min(xs)), math.floor(min(ys))
                    size = (math.ceil(max(xs)) - bx + 1, math.ceil(max(ys)) - by + 1)
                    _over(out, _mapped(edge, size, start, (n2[0] / 4, n2[1] / 4), along_, (bx, by)), bx, by)
        det = rx * ty - tx * ry
        if abs(det) < 0.02 * scale * scale:                # edge-on: nothing of the face to see
            continue
        # Map the piece's own pixels (u across, v down) straight onto this slice.
        ra, rb = int(a0), min(H, math.ceil(b0))
        src = (front if facing[i] >= 0 else back).crop((0, ra, W, rb))
        start = (origin[0] + ra * tx, origin[1] + ra * ty)
        xs = [start[0] + du * rx + dv * tx for du in (0, W) for dv in (0, rb - ra)]
        ys = [start[1] + du * ry + dv * ty for du in (0, W) for dv in (0, rb - ra)]
        bx, by = math.floor(min(xs)), math.floor(min(ys))
        size = (math.ceil(max(xs)) - bx + 1, math.ceil(max(ys)) - by + 1)
        _over(out, _mapped(src, size, start, (rx, ry), (tx, ty), (bx, by)), bx, by)

    image = Image.frombytes("RGBa", (w, h), np.clip(out, 0, 255).round().astype(np.uint8).tobytes()).convert("RGBA")
    result = {"image": image, "x": x0, "y": y0, "shadow": None}
    if not shadow:
        return result

    # The shadow falls away from the lamp, further for the parts held up higher.
    ground = (height - np.abs(r3[:, 2]) * W / 2 - np.abs(t3[:, 2]) * (vb - va) / 2).min()
    ground -= LIFT_MM * px_mm
    drop = np.array([-LIGHT[0], LIGHT[1]]) / LIGHT[2] * scale   # image px per piece px of height
    corners = []
    for i in range(len(va)):
        for u, v in ((uL[i], va[i] - ov), (uR[i], va[i] - ov), (uR[i], vb[i] + ov), (uL[i], vb[i] + ov)):
            z = height[i] + (u - W / 2) * r3[i, 2] + (v - vm[i]) * t3[i, 2]   # each corner at its own height
            corners.append(c[i] + (u - W / 2) * r[i] + (v - vm[i]) * t[i] + (z - ground) * drop)
    corners = np.array(corners)
    margin = 2 + 3 * 0.4 * px_mm * scale                   # room for the blur
    sx, sy = math.floor(corners[:, 0].min() - margin), math.floor(corners[:, 1].min() - margin)
    mask = Image.new("L", (math.ceil(corners[:, 0].max() + margin) - sx, math.ceil(corners[:, 1].max() + margin) - sy))
    draw = ImageDraw.Draw(mask)
    for quad in (corners - [sx, sy]).reshape(-1, 4, 2):
        draw.polygon([tuple(q) for q in quad], fill=255)
    result["shadow"] = (mask, sx, sy)
    return result


# ---------------------------------------------------------------- previews --

def scaled(im, s):
    if s >= 1:
        return im
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), LANCZOS)


def pile_view(pieces, sheet_size, rng, px_mm, max_side=2000):
    """All pieces dumped in a heap: random spots and angles, some face down."""
    W, H = sheet_size
    s = min(1.0, max_side / max(W * 1.9, H * 1.4))
    PW, PH = int(W * 1.9 * s), int(H * 1.4 * s)
    canvas = Image.new("RGB", (PW, PH), PREVIEW_BG)
    blur = ImageFilter.GaussianBlur(max(1.0, 0.4 * px_mm * s))

    def inside(v, at, size, room):  # keep every piece in the picture
        return v if size >= room else min(max(v, -at), room - at - size)

    for i in rng.permutation(len(pieces)):
        x, y = rng.normal(PW / 2, PW * 0.17), rng.normal(PH / 2, PH * 0.17)
        r = draw_bent(pieces[i]["shape"], px_mm, scale=s, angle=rng.uniform(0, 2 * np.pi),
                      face_down=rng.random() < 0.4, shadow=True)   # some land face down
        im = r["image"]
        x, y = inside(x, r["x"], im.width, PW), inside(y, r["y"], im.height, PH)
        mask, sx, sy = r["shadow"]
        canvas.paste((0, 0, 0), (round(x + sx), round(y + sy)), mask.filter(blur).point(lambda v: v * 45 // 100))
        canvas.paste(im, (round(x + r["x"]), round(y + r["y"])), im)
    return canvas


def exploded_view(pieces, sheet_size, px_mm, max_side=2000):
    """Pieces back in their original places, pulled slightly apart."""
    gap = 1.2 * px_mm
    ncols = max(p["col"] for p in pieces) + 1
    nrows = max(p["row"] for p in pieces) + 1
    W = sheet_size[0] + gap * (ncols + 1)
    H = sheet_size[1] + gap * (nrows + 1)
    s = min(1.0, max_side / max(W, H))
    canvas = Image.new("RGB", (int(W * s), int(H * s)), PREVIEW_BG)
    for p in pieces:
        im = scaled(p["image"], s)
        x = int((p["x"] + gap * (p["col"] + 1)) * s)
        y = int((p["y"] + gap * (p["row"] + 1)) * s)
        canvas.paste(im, (x, y), im)
    return canvas


# --------------------------------------------------------------------- cli --

def parse_pages(spec, count):
    if not spec:
        return list(range(count))
    pages = []
    try:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                pages.extend(range(int(a) if a.strip() else 1, (int(b) if b.strip() else count) + 1))
            else:
                pages.append(int(part))
    except ValueError:
        sys.exit(f"Could not read --pages {spec!r}; use something like 1,3-5")
    bad = sorted({p for p in pages if not 1 <= p <= count})
    if bad:
        sys.exit(f"Page(s) {bad} are outside 1-{count}")
    return [p - 1 for p in dict.fromkeys(pages)]


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Virtually print a PDF or text on A4 paper, shred it, and save every piece as an image.",
        epilog=__doc__.split("Examples", 1)[1].split("Requires")[0].rstrip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", nargs="?", type=Path,
                   help="PDF to shred, or a text file (.txt, .md, ...) to turn into a PDF first")
    p.add_argument("--text", help='text to print and shred instead of a file; \\n starts a new line, '
                                  '"-" reads from stdin')
    p.add_argument("--font", choices=FONTS, default="serif", help="font for text input (default serif)")
    p.add_argument("--font-size", type=float, default=12.0, help="font size in points for text input (default 12)")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: <input name>_shredded)")
    p.add_argument("--mode", choices=MODES, default="strip",
                   help="strip = 6 mm strips (default), cross = 4x40 mm, micro = 2x15 mm")
    p.add_argument("--width", type=float, help="cut width in mm (overrides --mode)")
    p.add_argument("--length", type=float, help="particle length in mm; turns strips into cross-cut")
    p.add_argument("--curl", choices=["off", *CURL], default="natural",
                   help="how much the pieces curl, like real paper (default natural); off = flat pieces")
    p.add_argument("--dpi", type=int, default=200, help="resolution of the virtual print (default 200)")
    p.add_argument("--pages", help="pages to shred, e.g. 1,3-5 (default: all)")
    p.add_argument("--skew", type=float, default=1.5,
                   help="max random feed angle in degrees, 0 = perfectly straight (default 1.5)")
    p.add_argument("--seed", type=int, help="random seed, for repeatable results")
    p.add_argument("--shuffle", action="store_true",
                   help="number pieces in random order, like a mixed-up shredder bin")
    p.add_argument("--background", default="transparent",
                   help="piece image background: transparent (default), white, black or #rrggbb")
    p.add_argument("--preview", action="store_true",
                   help="also save a pile image and an exploded view of each page")
    p.add_argument("--overwrite", action="store_true", help="replace an earlier output folder")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # Work out what to shred: a PDF, a text file, or text given on the command line.
    text = None
    if args.text is not None:
        if args.input is not None:
            sys.exit("Give either a file or --text, not both")
        text = sys.stdin.read() if args.text == "-" else args.text.replace("\\n", "\n")
        stem = "text"
    elif args.input is None:
        sys.exit('Give a PDF or text file to shred, or use --text "your text"')
    elif not args.input.is_file():
        sys.exit(f"File not found: {args.input}")
    else:
        stem = args.input.stem
        if args.input.suffix.lower() != ".pdf":
            try:
                text = args.input.read_bytes().decode("utf-8-sig")
            except UnicodeDecodeError:
                sys.exit(f"{args.input.name} is neither a PDF nor a UTF-8 text file")
    if text is not None:
        if not text.strip():
            sys.exit("The text is empty")
        if not 4 <= args.font_size <= 200:
            sys.exit("--font-size must be between 4 and 200")
    source_name = f"{stem}.pdf"

    width, length = MODES[args.mode]
    if args.width is not None:
        width = args.width
    if args.length is not None:
        length = args.length
    if width <= 0 or (length is not None and length <= 0):
        sys.exit("--width and --length must be positive")
    if not 50 <= args.dpi <= 1200:
        sys.exit("--dpi must be between 50 and 1200")
    try:
        bg = None if args.background.lower() == "transparent" else ImageColor.getrgb(args.background)
    except ValueError:
        sys.exit(f"Unknown colour for --background: {args.background}")

    made_pdf = None
    if text is not None:
        made_pdf = text_to_pdf(text, args.font, args.font_size)
        doc = fitz.open("pdf", made_pdf)
    else:
        try:
            doc = fitz.open(args.input)
        except Exception as e:
            sys.exit(f"Could not open {args.input}: {e}")
        if doc.needs_pass:
            sys.exit("This PDF is password protected")
    pages = parse_pages(args.pages, doc.page_count)

    out = args.out or Path.cwd() / f"{stem}_shredded"
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            sys.exit(f"{out} already exists and is not empty; add --overwrite or choose another -o folder")
        if not (out / "manifest.json").is_file():
            sys.exit(f"Not clearing {out}: it does not look like output from this script")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    if made_pdf is not None:
        (out / source_name).write_bytes(made_pdf)
        print(f"Made {source_name} from the text ({doc.page_count} A4 page(s))")

    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**32)
    rng = np.random.default_rng(seed)
    px_mm = args.dpi / 25.4
    cut = f"{width:g} mm strips" if length is None else f"{width:g} x {length:g} mm particles"
    curl = CURL.get(args.curl)
    print(f"Shredding {source_name}: {len(pages)} page(s) into {cut} at {args.dpi} dpi, "
          f"{'flat' if curl is None else args.curl + ' curl'} (seed {seed})")

    manifest = {
        "source": source_name, "made_from_text": text is not None, "dpi": args.dpi, "paper": "A4 210x297 mm",
        "cut_width_mm": width, "cut_length_mm": length, "curl": args.curl, "seed": seed,
        "coordinates": "x, y, width, height: where each piece lay, flat, on the fed (rotated) sheet, in pixels"
                       + ("; image_size: the curled piece as saved" if curl else ""),
        "pages": [],
    }
    total = 0
    for pno in pages:
        rgb = print_on_paper(render_a4(doc[pno], args.dpi), rng)
        angle = float(rng.uniform(-args.skew, args.skew)) if args.skew > 0 else 0.0
        rgb, alpha = feed(rgb, angle)
        pieces = shred(rgb, alpha, rng, px_mm, width, length)
        if curl or args.preview:   # their own random numbers, so the cuts don't depend on these options
            curl_rng = np.random.default_rng([seed, pno + 1, 1])
            for p in pieces:
                p["shape"] = bend(p, px_mm, curl, curl_rng)

        page_dir = out / f"page_{pno + 1:03d}"
        page_dir.mkdir()
        numbers = rng.permutation(len(pieces)) if args.shuffle else np.arange(len(pieces))
        records = []
        for p, num in zip(pieces, numbers):
            name = f"piece_{num + 1:04d}.png"
            im = draw_bent(p["shape"], px_mm)["image"] if curl else p["image"]
            if bg is not None:
                flat = Image.new("RGB", im.size, bg)
                flat.paste(im, mask=im.getchannel("A"))
                im = flat
            im.save(page_dir / name)
            records.append({
                "file": f"{page_dir.name}/{name}", "column": p["col"], "row": p["row"],
                "x": p["x"], "y": p["y"], "width": p["image"].width, "height": p["image"].height,
                "area_mm2": p["area_mm2"], **({"image_size": [im.width, im.height]} if curl else {}),
            })
        records.sort(key=lambda r: r["file"])
        manifest["pages"].append({
            "page": pno + 1, "feed_angle_deg": round(angle, 3),
            "sheet_px": [alpha.shape[1], alpha.shape[0]], "pieces": records,
        })

        if args.preview and pieces:
            prev = out / "previews"
            prev.mkdir(exist_ok=True)
            size = (alpha.shape[1], alpha.shape[0])
            pile_rng = np.random.default_rng([seed, pno + 1, 2])
            pile_view(pieces, size, pile_rng, px_mm).save(prev / f"page_{pno + 1:03d}_pile.jpg", quality=90)
            exploded_view(pieces, size, px_mm).save(prev / f"page_{pno + 1:03d}_exploded.jpg", quality=90)

        total += len(pieces)
        print(f"  page {pno + 1}: {len(pieces)} pieces (fed at {angle:+.2f} deg)")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done: {total} pieces saved in {out}")


if __name__ == "__main__":
    main()
