"""Figure 1 of the white paper: one DocShred test page, the whole sheet and a few of its pieces from each shredder,
flat and curled. Needs the dataset's test files (download.py --configs strip cross micro strip_curled cross_curled
micro_curled --splits test).

  python make_samples.py DATA_DIR out.png [page_index]
"""
import glob, io, sys
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

data, out = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
INK = (40, 40, 40)

def row(config):
    f = sorted(glob.glob(f"{data}/{config}/test-*.parquet"))[0]
    return pq.ParquetFile(f).read_row_group(0).slice(k, 1).to_pylist()[0]

def img(b): return Image.open(io.BytesIO(b["bytes"])).convert("RGBA")

def middle_run(r, n, pick):
    """n pieces from the middle of the sheet, in their order on the page: neighbours, as the models must find them."""
    P = r["pieces"]; W, H = r["sheet_width"], r["sheet_height"]
    return sorted(pick(P, W, H), key=lambda p: (p["row"], p["column"]))[:n]

def strip_pick(P, W, H): return [p for p in P if abs(p["x"] + p["width"] / 2 - W / 2) < W * 0.18]
def grid_pick(P, W, H):
    c = min(P, key=lambda p: abs(p["x"] - W * 0.42) + abs(p["y"] - H * 0.35))
    return [p for p in P if c["column"] <= p["column"] < c["column"] + 6 and c["row"] <= p["row"] < c["row"] + 2]

flat = {c: row(c) for c in ("strip", "cross", "micro")}
curl = {c: row(c + "_curled") for c in flat}
assert len({r["page_id"] for r in list(flat.values()) + list(curl.values())}) == 1
font = ImageFont.load_default(size=22)
GAP, PAD = 8, 24

def block(r, idx, s, grid):
    """Pieces idx of row r at scale s: in their rows and columns (grid) or side by side."""
    ims = {i: img(r["pieces"][i]["image"]) for i in idx}
    ims = {i: im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS) for i, im in ims.items()}
    P = r["pieces"]
    if not grid:
        cells = [[i for i in idx]]
    else:
        rows = sorted({P[i]["row"] for i in idx})
        cells = [sorted((i for i in idx if P[i]["row"] == q), key=lambda i: P[i]["column"]) for q in rows]
    ncol = max(len(l) for l in cells)
    cw = [max((ims[l[k]].width for l in cells if k < len(l)), default=0) for k in range(ncol)]   # width of each column
    rh = [max(ims[i].height for i in line) for line in cells]
    out = Image.new("RGBA", (sum(cw) + GAP * (ncol - 1), sum(rh) + GAP * (len(rh) - 1)), (0, 0, 0, 0))
    y = 0
    for line, h in zip(cells, rh):
        x = 0
        for k, i in enumerate(line):
            out.alpha_composite(ims[i], (x + (cw[k] - ims[i].width) // 2, y)); x += cw[k] + GAP
        y += h + GAP
    return out

target = img(flat["strip"]["target"]); s0 = 0.3
target = target.resize((round(target.width * s0), round(target.height * s0)), Image.LANCZOS)
blocks = []
for c, pick, n, s, grid in (("strip", strip_pick, 10, s0, False), ("cross", grid_pick, 12, 0.8, True), ("micro", grid_pick, 12, 1.3, True)):
    idx = [flat[c]["pieces"].index(p) for p in middle_run(flat[c], n, pick)]
    blocks.append([(f"{c}-cut, flat", block(flat[c], idx, s, grid)), (f"{c}-cut, curled", block(curl[c], idx, s, grid))])

# top row: the sheet, then strip-cut flat and curled; bottom row: cross-cut and micro-cut, flat and curled
LAB = 34
def row_of(items, x0, y0):
    x = x0
    for name, im in items:
        d.text((x, y0), name, fill=INK, font=font); canvas.alpha_composite(im, (x, y0 + LAB)); x += max(im.width, d.textlength(name, font=font)) + 3 * PAD
    return x
top = [("whole sheet (target)", target)] + blocks[0]; bottom = blocks[1] + blocks[2]
wid = lambda items: sum(max(im.width, font.getlength(n)) + 3 * PAD for n, im in items) - 3 * PAD
hgt = lambda items: max(im.height for _, im in items) + LAB
W = 2 * PAD + int(max(wid(top), wid(bottom))); H = PAD + hgt(top) + 2 * PAD + hgt(bottom) + PAD
canvas = Image.new("RGBA", (W, H), (236, 236, 236, 255)); d = ImageDraw.Draw(canvas)
row_of(top, PAD, PAD); row_of(bottom, PAD, PAD + hgt(top) + 2 * PAD)
canvas.convert("RGB").save(out, optimize=True); print(out, canvas.size, flat["strip"]["page_id"], flat["strip"]["doc_category"])
