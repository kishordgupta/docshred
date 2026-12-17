#!/usr/bin/env python3
"""
make_dataset.py: build a large shredded-document dataset from DocLayNet with shred.py.

Every DocLayNet page (80,863 real pages from financial reports, scientific
articles, laws and regulations, government tenders, manuals and patents) is
printed on A4, fed into the virtual shredder once, and that same sheet is cut
three ways: strip-cut (6 mm), cross-cut (4 x 40 mm) and micro-cut (2 x 15 mm).
Each row holds the pieces in random order (the input), the whole sheet as it
went into the shredder (the target), where every piece belongs on it, and the
page's text. DocLayNet's own train / val / test split is kept, so no document
appears in two splits.

The curled configs (strip_curled, cross_curled, micro_curled) are made from the
flat ones: the same rows, pieces and targets, with every piece bent and twisted
like real shredded paper and drawn as seen from above.

Steps
  python make_dataset.py index  --doclaynet RAW --out OUT     list the pages and their splits
  python make_dataset.py sample --out OUT -n 40 --dpi 150     time and size a few pages
  python make_dataset.py run    --out OUT --workers 96        build every shard (resumable)
  python make_dataset.py curl   --out OUT --workers 96        curled copies of the finished shards (resumable)
  python make_dataset.py check  --out OUT                     rebuild pages from pieces; load with `datasets`
  python make_dataset.py card   --out OUT                     README.md with statistics, checksums

RAW must contain COCO/{train,val,test}.json from DocLayNet_core.zip and the
PDF/ and JSON/ folders from DocLayNet_extra.zip.
Requires: pip install pymupdf==1.26.5 pillow==11.3.0 numpy==2.0.2 pyarrow datasets
"""

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one thread per worker; parallelism comes from the workers

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shred as S  # noqa: E402

VERSION = "1.0.0"
SPLITS = ("train", "val", "test")
CONFIGS = [  # name, cut width mm, cut length mm (None = full-length strips), DIN 66399 level
    ("strip", 6.0, None, "P-2"),
    ("cross", 4.0, 40.0, "P-4"),
    ("micro", 2.0, 15.0, "P-5"),
]
SKEW_DEG = 1.5          # sheets go in up to this far off straight
FINE_GRAIN = 0.0        # no pixel-level paper noise: invisible at this resolution, and it makes images incompressible
IMAGE_FORMAT = "WEBP"   # lossless: every pixel exact, about 40% smaller than PNG
PAGES_PER_SHARD = 100   # one Parquet file per config holds this many pages
ROWS_PER_GROUP = 4      # small row groups, so streaming readers fetch little at a time
CURLED = "_curled"      # config name suffix of the curled copies
CURL_LEVELS = ("light", "natural", "strong")   # each page gets one of these (shred.CURL), at random
CURLED_EFFORT = (75, 2) # WebP quality and method for curled pieces: still lossless, 3-6x faster, 2-5% bigger


# ------------------------------------------------------------------ schema --

def features(curled=False):
    """The `datasets` feature spec; its Arrow schema carries it, so images decode on load."""
    from datasets import Features, Image as HFImage, Value
    try:
        from datasets import List
        listof = List
    except ImportError:  # datasets < 4
        def listof(f):
            return [f]
    piece = {
        "image": HFImage(), "x": Value("int32"), "y": Value("int32"),
        "width": Value("int32"), "height": Value("int32"),
        "column": Value("int32"), "row": Value("int32"), "area_mm2": Value("float32"),
    }
    return Features({
        "page_id": Value("string"), "doc_category": Value("string"), "collection": Value("string"),
        "doc_name": Value("string"), "page_no": Value("int32"), "text": Value("string"),
        "dpi": Value("int32"), "cut_width_mm": Value("float32"), "cut_length_mm": Value("float32"),
        "feed_angle_deg": Value("float32"), "sheet_width": Value("int32"), "sheet_height": Value("int32"),
        "seed": Value("int64"), "num_pieces": Value("int32"), **({"curl": Value("string")} if curled else {}),
        "target": HFImage(), "pieces": listof(piece),
    })


# ------------------------------------------------------------------- pages --

def png(img, effort=(100, 4)):
    buf = io.BytesIO()
    if IMAGE_FORMAT == "WEBP":   # lossless; quality and method only trade time for size
        img.save(buf, "WEBP", lossless=True, quality=effort[0], method=effort[1])
    else:
        img.save(buf, "PNG")
    return buf.getvalue()


def page_seed(page_id):
    return int(page_id[:15], 16)  # from DocLayNet's page hash: same page, same shred, in any order


def page_text(json_path):
    try:
        cells = json.loads(json_path.read_text())["cells"]
    except (OSError, ValueError, KeyError):
        return ""
    return "\n".join(c["text"] for c in cells if c.get("text", "").strip())


def shred_page(page, raw, dpi):
    """Print, feed and shred one page three ways. Returns {config: row}."""
    pid = page["page_id"]
    seed = page_seed(pid)
    rng = np.random.default_rng([seed, 0])
    with S.fitz.open(raw / "PDF" / f"{pid}.pdf") as doc:
        sheet = S.render_a4(doc[0], dpi)
    rgb = S.print_on_paper(sheet, rng, fine_grain=FINE_GRAIN)
    angle = float(rng.uniform(-SKEW_DEG, SKEW_DEG))
    rgb, alpha = S.feed(rgb, angle)
    target = Image.fromarray(np.dstack([rgb, alpha * 255]).round().clip(0, 255).astype(np.uint8))
    common = {
        "page_id": pid, "doc_category": page["doc_category"], "collection": page["collection"],
        "doc_name": page["doc_name"], "page_no": page["page_no"], "text": page_text(raw / "JSON" / f"{pid}.json"),
        "dpi": dpi, "feed_angle_deg": round(angle, 4), "sheet_width": alpha.shape[1], "sheet_height": alpha.shape[0],
        "seed": seed, "target": {"bytes": png(target), "path": None},
    }
    px_mm = dpi / 25.4
    rows = {}
    for ci, (name, width, length, _) in enumerate(CONFIGS):
        crng = np.random.default_rng([seed, ci + 1])
        pieces = S.shred(rgb, alpha, crng, px_mm, width, length)
        rows[name] = dict(common, cut_width_mm=width, cut_length_mm=length, num_pieces=len(pieces), pieces=[{
            "image": {"bytes": png(p["image"]), "path": None}, "x": p["x"], "y": p["y"],
            "width": p["image"].width, "height": p["image"].height,
            "column": p["col"], "row": p["row"], "area_mm2": p["area_mm2"],
        } for p in (pieces[i] for i in crng.permutation(len(pieces)))])
    return rows


# ----------------------------------------------------------------- shards --

def units(out):
    """Work units: (split, shard number, shard count, pages)."""
    pages = [json.loads(line) for line in (out / "pages.jsonl").open()]
    result = []
    for split in SPLITS:
        sp = [p for p in pages if p["split"] == split]
        n = -(-len(sp) // PAGES_PER_SHARD)
        result += [(split, i, n, sp[i * PAGES_PER_SHARD:(i + 1) * PAGES_PER_SHARD]) for i in range(n)]
    return result


def shard_path(out, config, split, i, n):
    return out / "data" / config / f"{split}-{i:05d}-of-{n:05d}.parquet"


_STATE = {}


def _init(raw, out, dpi, nice):
    os.nice(nice)
    _STATE.update(raw=Path(raw), out=Path(out), dpi=dpi, schema=features().arrow_schema)


def build_unit(unit):
    split, i, n, pages = unit
    raw, out, dpi, schema = _STATE["raw"], _STATE["out"], _STATE["dpi"], _STATE["schema"]
    done = out / "logs" / "units" / f"{split}-{i:05d}.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    tmp = {c[0]: shard_path(out, c[0], split, i, n).with_suffix(".parquet.tmp") for c in CONFIGS}
    for p in tmp.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    writers = {c: pq.ParquetWriter(p, schema, compression="zstd") for c, p in tmp.items()}
    pending = {c[0]: [] for c in CONFIGS}
    stats = {"split": split, "shard": i, "pages": 0, "failed": [],
             "pieces": {c[0]: 0 for c in CONFIGS}, "piece_area_mm2": {c[0]: 0.0 for c in CONFIGS},
             "categories": {}}

    def flush(c):
        if pending[c]:
            writers[c].write_table(pa.Table.from_pylist(pending[c], schema=schema))
            pending[c].clear()

    for page in pages:
        try:
            rows = shred_page(page, raw, dpi)
        except Exception as e:  # a broken PDF is skipped in every config, keeping configs aligned
            stats["failed"].append({"page_id": page["page_id"], "error": f"{type(e).__name__}: {e}"})
            continue
        stats["pages"] += 1
        stats["categories"][page["doc_category"]] = stats["categories"].get(page["doc_category"], 0) + 1
        for c, row in rows.items():
            stats["pieces"][c] += row["num_pieces"]
            stats["piece_area_mm2"][c] += sum(p["area_mm2"] for p in row["pieces"])
            pending[c].append(row)
            if len(pending[c]) >= ROWS_PER_GROUP:
                flush(c)
    for c in writers:
        flush(c)
        writers[c].close()
        final = shard_path(out, c, split, i, n)
        tmp[c].replace(final)
        stats.setdefault("bytes", {})[c] = final.stat().st_size
    stats["seconds"] = round(time.time() - t0, 1)
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(stats))
    return stats


# ----------------------------------------------------------------- curling --

def curl_level(seed):
    """How strongly a page's pieces curl: the same in every config, so configs compare page by page."""
    return CURL_LEVELS[int(np.random.default_rng([seed, 4]).integers(len(CURL_LEVELS)))]


def curl_row(row, ci):
    """A flat row with every piece bent and drawn as seen from above.

    Everything else is kept as it is: the pieces' order and their places and sizes on
    the sheet, the target's bytes, the text. Returns the row and, per piece, the
    paper area seen from above and the paper area flat (in pixels).
    """
    level = curl_level(row["seed"])
    rng = np.random.default_rng([row["seed"], ci + 1, 1])  # apart from the cuts' random numbers
    px_mm = row["dpi"] / 25.4
    pieces, seen, flat = [], [], []
    for p in row["pieces"]:
        img = Image.open(io.BytesIO(p["image"]["bytes"])).convert("RGBA")
        bent = S.draw_bent(S.bend({"image": img}, px_mm, S.CURL[level], rng), px_mm)["image"]
        flat.append(float(np.asarray(img.getchannel("A"), np.float32).sum()) / 255)
        seen.append(float(np.asarray(bent.getchannel("A"), np.float32).sum()) / 255)
        pieces.append(dict(p, image={"bytes": png(bent, CURLED_EFFORT), "path": None}))
    return dict(row, curl=level, pieces=pieces), seen, flat


def curl_units(out):
    """Curling work: (config index, config, flat shard), slowest configs first."""
    todo = []
    for ci, (c, *_) in reversed(list(enumerate(CONFIGS))):
        todo += [(ci, c, str(f)) for f in sorted((out / "data" / c).glob("*.parquet"))]
    return todo


def _init_curl(out, nice):
    os.nice(nice)
    _STATE.update(out=Path(out), schema=features(curled=True).arrow_schema)


def curl_unit(unit):
    ci, c, src = unit
    out, schema = _STATE["out"], _STATE["schema"]
    src = Path(src)
    done = out / "logs" / "curled_units" / f"{c}-{src.stem}.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    dst = out / "data" / f"{c}{CURLED}" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    stats = {"config": c + CURLED, "split": src.name.split("-")[0], "file": src.name, "pages": 0, "pieces": 0,
             "failed": [], "levels": {k: 0 for k in CURL_LEVELS},
             "seen": {k: 0.0 for k in CURL_LEVELS}, "flat": {k: 0.0 for k in CURL_LEVELS}}
    pf = pq.ParquetFile(src)
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for g in range(pf.num_row_groups):   # the flat file's row groups, kept as they are
            rows = []
            for row in pf.read_row_group(g).to_pylist():
                try:
                    curled, seen, flat = curl_row(row, ci)
                except Exception as e:
                    stats["failed"].append({"page_id": row["page_id"], "error": f"{type(e).__name__}: {e}"})
                    continue
                rows.append(curled)
                stats["pages"] += 1
                stats["pieces"] += len(seen)
                stats["levels"][curled["curl"]] += 1
                stats["seen"][curled["curl"]] += sum(seen)
                stats["flat"][curled["curl"]] += sum(flat)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    tmp.replace(dst)
    stats["bytes"] = dst.stat().st_size
    stats["seconds"] = round(time.time() - t0, 1)
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(stats))
    return stats


# ---------------------------------------------------------------- commands --

def cmd_index(args):
    raw, out = Path(args.doclaynet), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pages, docs = [], {}
    for split in SPLITS:
        coco = json.loads((raw / "COCO" / f"{split}.json").read_text())
        for im in coco["images"]:
            pid = im["file_name"].rsplit(".", 1)[0]
            docs.setdefault(im["doc_name"], set()).add(split)
            pages.append({"page_id": pid, "split": split, "doc_category": im["doc_category"],
                          "collection": im["collection"], "doc_name": im["doc_name"], "page_no": im["page_no"]})
    ids = [p["page_id"] for p in pages]
    assert len(ids) == len(set(ids)), "a page is listed twice"
    leaks = sorted(d for d, s in docs.items() if len(s) > 1)
    missing = [p["page_id"] for p in pages if not (raw / "PDF" / f"{p['page_id']}.pdf").is_file()]
    random.Random(0).shuffle(pages)          # shards mix documents and categories
    order = {s: k for k, s in enumerate(SPLITS)}
    pages.sort(key=lambda p: order[p["split"]])
    with (out / "pages.jsonl").open("w") as f:
        for p in pages:
            f.write(json.dumps(p) + "\n")
    print(f"{len(pages)} pages from {len(docs)} documents; "
          + ", ".join(f"{s} {sum(p['split'] == s for p in pages)}" for s in SPLITS))
    print(f"documents in more than one split: {len(leaks)} {leaks[:5]}")
    print(f"pages without a PDF: {len(missing)} {missing[:5]}")


def cmd_sample(args):
    out = Path(args.out)
    pages = [json.loads(line) for line in (out / "pages.jsonl").open()]
    pick = random.Random(1).sample(pages, args.n)
    raw, schema = Path(args.doclaynet), features().arrow_schema
    t0, sizes, counts = time.time(), {c[0]: [] for c in CONFIGS}, {c[0]: [] for c in CONFIGS}
    for page in pick:
        rows = shred_page(page, raw, args.dpi)
        for c, row in rows.items():
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pylist([row], schema=schema), buf, compression="zstd")
            sizes[c].append(buf.tell())
            counts[c].append(row["num_pieces"])
    per_page = (time.time() - t0) / args.n
    total = 0
    for c, _, _, _ in CONFIGS:
        mb = np.mean(sizes[c]) / 1e6
        total += mb
        print(f"{c:6s} {np.mean(counts[c]):7.0f} pieces/page  {mb:6.2f} MB/page  -> {mb * 80863 / 1000:7.1f} GB for all pages")
    print(f"all    {total:6.2f} MB/page -> {total * 80863 / 1000:.0f} GB; {per_page:.2f} s/page on one core "
          f"-> {per_page * 80863 / 3600:.0f} core-hours")


def cmd_run(args):
    out = Path(args.out)
    todo = units(out)
    left = [u for u in todo if not (out / "logs" / "units" / f"{u[0]}-{u[1]:05d}.json").exists()]
    print(f"{len(todo)} shards per config, {len(left)} still to build, {args.workers} workers, dpi {args.dpi}", flush=True)
    t0, done, pages = time.time(), 0, 0
    with Pool(args.workers, initializer=_init, initargs=(args.doclaynet, args.out, args.dpi, args.nice)) as pool:
        for st in pool.imap_unordered(build_unit, left):
            done += 1
            pages += st["pages"]
            rate = pages / max(1e-9, time.time() - t0)
            eta = (len(left) - done) * PAGES_PER_SHARD / max(rate, 1e-9)
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(left)} shards  {pages} pages  "
                  f"{rate:.1f} pages/s  ~{eta / 3600:.1f} h left  failed {len(st['failed'])}", flush=True)
    print("all shards built", flush=True)


def cmd_curl(args):
    out = Path(args.out)
    flat_left = [u for u in units(out) if not (out / "logs" / "units" / f"{u[0]}-{u[1]:05d}.json").exists()]
    if flat_left:
        sys.exit(f"{len(flat_left)} flat shards are not built yet; run `run` first")
    todo = curl_units(out)
    left = [u for u in todo if not (out / "logs" / "curled_units" / f"{u[1]}-{Path(u[2]).stem}.json").exists()]
    print(f"{len(todo)} shards to curl, {len(left)} still to do, {args.workers} workers", flush=True)
    t0, done, pages, failed = time.time(), 0, 0, 0
    with Pool(args.workers, initializer=_init_curl, initargs=(args.out, args.nice)) as pool:
        for st in pool.imap_unordered(curl_unit, left):
            done += 1
            pages += st["pages"]
            failed += len(st["failed"])
            eta = (time.time() - t0) / done * (len(left) - done)
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(left)} shards  {st['config']} {st['file']}  "
                  f"{pages} pages  ~{eta / 3600:.1f} h left  failed {failed}", flush=True)
    print("all shards curled", flush=True)


def cmd_check(args):
    """Put every piece back where it belongs and compare with the target sheet."""
    out = Path(args.out)
    rng = random.Random(2)
    worst = {}
    for c, _, _, _ in CONFIGS:
        files = sorted((out / "data" / c).glob("*.parquet"))
        cover, diff, rows_checked = [], [], 0
        for f in rng.sample(files, min(args.files, len(files))):
            pf = pq.ParquetFile(f)
            table = pf.read_row_group(rng.randrange(pf.num_row_groups))
            for row in table.to_pylist():
                tgt = np.asarray(Image.open(io.BytesIO(row["target"]["bytes"])), dtype=np.float32)
                acc = np.zeros(tgt.shape[:2], np.float32)
                err = 0.0
                for p in row["pieces"]:
                    im = np.asarray(Image.open(io.BytesIO(p["image"]["bytes"])), dtype=np.float32)
                    x, y, h, w = p["x"], p["y"], im.shape[0], im.shape[1]
                    acc[y:y + h, x:x + w] += im[..., 3] / 255
                    solid = np.pad(im[..., 3] == 255, 1)
                    inner = np.ones((h, w), bool)   # away from the cut edges, which are lightened on purpose
                    for dy in range(3):
                        for dx in range(3):
                            inner &= solid[dy:dy + h, dx:dx + w]
                    if inner.any():
                        err = max(err, float(np.abs(im[..., :3][inner] - tgt[y:y + h, x:x + w, :3][inner]).max()))
                paper = tgt[..., 3] / 255
                cover.append(float(np.minimum(acc, 1).sum() / paper.sum()))
                diff.append(err)
                rows_checked += 1
        worst[c] = {"rows": rows_checked, "min_coverage": min(cover), "mean_coverage": float(np.mean(cover)),
                    "max_interior_pixel_diff": max(diff)}
        print(f"{c:6s} {rows_checked} pages: pieces cover {min(cover):.4%} (worst) / {np.mean(cover):.4%} (mean) "
              f"of the sheet; largest interior pixel difference {max(diff):.0f}")
    curled = [(ci, c) for ci, (c, *_) in enumerate(CONFIGS) if (out / "data" / f"{c}{CURLED}").is_dir()]
    for ci, c in curled:
        worst[c + CURLED] = check_curled(out, ci, c, rng, args.files)
    from datasets import load_dataset
    for c in [c[0] for c in CONFIGS] + [c + CURLED for _, c in curled]:
        files = sorted(str(f) for f in (out / "data" / c).glob("val-*.parquet"))[:1]
        ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
        row = next(iter(ds))
        print(f"{c:13s} loads with datasets: target {row['target'].size} {row['target'].mode}, "
              f"{len(row['pieces'])} pieces, first {row['pieces'][0]['image'].size} {row['pieces'][0]['image'].mode}"
              + (f", curl {row['curl']}" if "curl" in row else ""))
    (out / "logs" / "check.json").write_text(json.dumps(worst, indent=2))
    sys.stdout.flush()
    os._exit(0)   # threads left by the streaming readers can hang a normal interpreter exit


def check_curled(out, ci, c, rng, nfiles):
    """A curled shard must match its flat shard row for row, and its pieces must be redrawn from the flat ones."""
    name = c + CURLED
    files = sorted((out / "data" / name).glob("*.parquet"))
    flat_files = sorted((out / "data" / c).glob("*.parquet"))
    assert [f.name for f in files] == [f.name for f in flat_files], f"{name}: not every flat shard has a curled copy"
    same_rows = same_labels = same_targets = rows_checked = redrawn = pieces_checked = 0
    pages = 0
    for f in files:   # rows: every file, cheaply
        a = pq.read_table(f, columns=["page_id", "num_pieces"]).to_pylist()
        b = pq.read_table(out / "data" / c / f.name, columns=["page_id", "num_pieces"]).to_pylist()
        pages += len(a)
        same_rows += a == b
    keys = ("x", "y", "width", "height", "column", "row", "area_mm2")
    for f in rng.sample(files, min(nfiles, len(files))):   # everything else: a sample
        cf, ff = pq.ParquetFile(f), pq.ParquetFile(out / "data" / c / f.name)
        g = rng.randrange(cf.num_row_groups)
        for crow, frow in zip(cf.read_row_group(g).to_pylist(), ff.read_row_group(g).to_pylist()):
            rows_checked += 1
            same_targets += crow["target"]["bytes"] == frow["target"]["bytes"]
            same_labels += [[p[k] for k in keys] for p in crow["pieces"]] == [[p[k] for k in keys] for p in frow["pieces"]]
            again, _, _ = curl_row(frow, ci)      # the curled pieces are exactly what the code makes from the flat ones
            for p, q in zip(crow["pieces"], again["pieces"]):
                pieces_checked += 1
                a = np.asarray(Image.open(io.BytesIO(p["image"]["bytes"])))
                b = np.asarray(Image.open(io.BytesIO(q["image"]["bytes"])))
                redrawn += a.shape == b.shape and bool((a == b).all())
    result = {"files": len(files), "files_matching_flat_rows": same_rows, "pages": pages,
              "rows": rows_checked, "rows_with_same_target": same_targets, "rows_with_same_labels": same_labels,
              "pieces": pieces_checked, "pieces_redrawn_exactly": redrawn}
    print(f"{name:13s} {same_rows}/{len(files)} files have the flat rows in the same order ({pages} pages); "
          f"of {rows_checked} rows checked, {same_targets} same target, {same_labels} same piece labels; "
          f"{redrawn}/{pieces_checked} pieces redrawn exactly from the flat ones")
    return result


def cmd_card(args):
    out = Path(args.out)
    stats = [json.loads(f.read_text()) for f in sorted((out / "logs" / "units").glob("*.json"))]
    agg = {}
    for st in stats:
        a = agg.setdefault(st["split"], {"pages": 0, "failed": 0, "pieces": {c[0]: 0 for c in CONFIGS},
                                         "bytes": {c[0]: 0 for c in CONFIGS}, "categories": {}})
        a["pages"] += st["pages"]
        a["failed"] += len(st["failed"])
        for c in a["pieces"]:
            a["pieces"][c] += st["pieces"][c]
            a["bytes"][c] += st["bytes"][c]
        for k, v in st["categories"].items():
            a["categories"][k] = a["categories"].get(k, 0) + v
    curled = {}
    for f in sorted((out / "logs" / "curled_units").glob("*.json")):
        st = json.loads(f.read_text())
        a = curled.setdefault(st["config"], {}).setdefault(st["split"], {
            "pages": 0, "pieces": 0, "bytes": 0, "failed": 0,
            "levels": {k: 0 for k in CURL_LEVELS}, "seen": {k: 0.0 for k in CURL_LEVELS},
            "flat": {k: 0.0 for k in CURL_LEVELS}})
        for k in ("pages", "pieces", "bytes"):
            a[k] += st[k]
        a["failed"] += len(st["failed"])
        for k in CURL_LEVELS:
            a["levels"][k] += st["levels"][k]
            a["seen"][k] += st["seen"][k]
            a["flat"][k] += st["flat"][k]
    (out / "stats.json").write_text(json.dumps({"flat": agg, "curled": curled}, indent=2))
    files = sorted((out / "data").rglob("*.parquet"))
    with Pool(min(16, args.workers)) as pool:
        digests = pool.map(sha256, files)
    (out / "SHA256SUMS").write_text("".join(f"{d}  {f.relative_to(out)}\n" for d, f in zip(digests, files)))
    check = json.loads((out / "logs" / "check.json").read_text()) if (out / "logs" / "check.json").exists() else {}
    shutil.copy(args.license_file, out / "LICENSE")
    (out / "code").mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    for name in ("shred.py", "make_dataset.py"):
        shutil.copy(here / name, out / "code" / name)
    (out / "README.md").write_text(card_text(agg, curled, check, args.dpi))
    print(json.dumps({"flat": agg, "curled": curled}, indent=2))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def card_text(agg, curled, check, dpi):
    """The dataset card (README.md) for the Hugging Face Hub."""
    split_name = {"train": "train", "val": "validation", "test": "test"}
    names = [c for c, *_ in CONFIGS] + [c + CURLED for c, *_ in CONFIGS if c + CURLED in curled]
    yaml_configs = "".join(
        f"- config_name: {c}\n  data_files:\n"
        + "".join(f"  - split: {split_name[s]}\n    path: data/{c}/{s}-*\n" for s in SPLITS)
        + ("  default: true\n" if c == "strip" else "")
        for c in names).rstrip()
    pages = {s: agg.get(s, {}).get("pages", 0) for s in SPLITS}
    total_pages = sum(pages.values())
    has_curled = bool(curled)
    fmt = "lossless WebP" if IMAGE_FORMAT == "WEBP" else "PNG"

    def gb(n):
        return f"{n / 1e9:,.1f} GB"

    rows, total_bytes = [], 0
    for c, w, l, din in CONFIGS:
        cut = f"{w:g} mm strips" if l is None else f"{w:g} × {l:g} mm"
        for name, shape in ((c, "flat"), (c + CURLED, "curled")):
            if shape == "curled" and name not in curled:
                continue
            pieces = [agg.get(s, {}).get("pieces", {}).get(c, 0) for s in SPLITS]
            if shape == "flat":
                size = sum(agg.get(s, {}).get("bytes", {}).get(c, 0) for s in SPLITS)
            else:
                size = sum(v["bytes"] for v in curled[name].values())
            total_bytes += size
            rows.append(f"| `{name}` | {cut} | {din} | {shape} | " + " | ".join(f"{n:,}" for n in pieces)
                        + f" | {sum(pieces) / max(total_pages, 1):,.0f} | {gb(size)} |")
    cats = {}
    for s in SPLITS:
        for k, v in agg.get(s, {}).get("categories", {}).items():
            cats.setdefault(k, {})[s] = v
    cat_rows = "\n".join(f"| {k.replace('_', ' ')} | " + " | ".join(f"{cats[k].get(s, 0):,}" for s in SPLITS) + " |"
                         for k in sorted(cats))
    failed = sum(agg.get(s, {}).get("failed", 0) for s in SPLITS)
    check_rows = "\n".join(
        f"| `{c}` | {v['rows']} | {v['min_coverage']:.3%} | {v['mean_coverage']:.3%} | {v['max_interior_pixel_diff']:.0f} |"
        for c, v in check.items() if "min_coverage" in v)
    curled_check_rows = "\n".join(
        f"| `{c}` | {v['files_matching_flat_rows']:,} of {v['files']:,} | {v['rows_with_same_target']} of {v['rows']} "
        f"| {v['rows_with_same_labels']} of {v['rows']} | {v['pieces_redrawn_exactly']:,} of {v['pieces']:,} |"
        for c, v in check.items() if "files_matching_flat_rows" in v)

    # How much of each piece's paper shows from above, by curl level and config.
    level_rows = []
    for k in CURL_LEVELS:
        r = S.CURL[k]
        cells = []
        for c, *_ in CONFIGS:
            v = curled.get(c + CURLED, {})
            seen = sum(x["seen"][k] for x in v.values())
            flat = sum(x["flat"][k] for x in v.values())
            cells.append(f"{min(1.0, seen / flat):.0%}" if flat else "–")   # anti-aliased edges can add a little
        n = sum(x["levels"][k] for x in curled.get(CONFIGS[0][0] + CURLED, {}).values())
        level_rows.append(f"| `{k}` | {r['radius'][0]}–{r['radius'][1]} mm | {r['twist']:g}°/mm | {n:,} | "
                          + " | ".join(cells) + " |")
    curled_failed = sum(x["failed"] for v in curled.values() for x in v.values())

    curled_intro = """
Every configuration also comes **curled** (`strip_curled`, `cross_curled`,
`micro_curled`): the same rows with the same pieces, but each piece bent and twisted
the way shredded paper comes out of a shredder, lit from one side, and drawn as seen
from above. Curled rows match flat rows one to one, piece for piece, so they can also
be used to learn to flatten pieces.
""" if has_curled else ""
    curled_section = f"""
## Curled pieces

In the `*_curled` configurations each piece is modelled as a ribbon of paper: it keeps
its true length and width but is bent along its length, with a bend that wanders and
an occasional sharp crease, and twisted a little. Short particles curl tighter than
long strips. The piece is then turned to the side that shows most of it, stood with
the end that was at the top of the page at the top, and drawn from above under a soft
light from the upper left. Where it bends away it looks shorter and darker; where it
turns over, its blank back shows, with the print faintly showing through. There is no
shadow and no background, so pieces can be put on any surface.

Each page gets one of three curl levels at random, the same in every configuration:

| `curl` | Bend radius | Twist | Pages | Paper seen from above: strip | cross | micro |
|---|---|---|---|---|---|---|
{chr(10).join(level_rows)}

A curled row is its flat row with only the piece images replaced (and `curl` added):
the same pages in the same order in files of the same name, the same pieces in the same
order, the same `x`, `y`, `width`, `height`, `column`, `row` and `area_mm2`, which
still describe the flat piece and where it lies on the sheet, and a byte-identical
`target`. So `zip`-ing a flat and a curled split gives, for every piece, the curled
picture and the flat one.
""" if has_curled else ""
    curled_fields = """| `curl` | string | curled configs only: `light`, `natural` or `strong` |
""" if has_curled else ""
    curled_steps = f"""7. For the curled configurations, each flat piece is bent as described under
   *Curled pieces*, with its own random numbers (so the flat pieces don't depend on
   them), and drawn at the same {dpi} dpi. {f"{curled_failed} page(s) could not be curled and were left out." if curled_failed else "Every page was curled."}
""" if has_curled else ""
    curled_checks = f"""
Every curled file was compared with its flat file, and a sample of rows in detail:

| Config | Files with the flat rows in the same order | Rows with byte-identical `target` | Rows with the same piece labels | Pieces redrawn exactly from the flat pieces |
|---|---|---|---|---|
{curled_check_rows}
""" if curled_check_rows else ""

    curled_loading = """
Flat and curled pieces side by side:

```python
flat = load_dataset("USER/DocShred", "cross", split="validation", streaming=True)
curled = load_dataset("USER/DocShred", "cross_curled", split="validation", streaming=True)
for f, c in zip(flat, curled):
    assert f["page_id"] == c["page_id"]
    for fp, cp in zip(f["pieces"], c["pieces"]):
        fp["image"], cp["image"]   # the same piece, flat and curled
    break
```
""" if has_curled else ""
    curled_use = ("- Making all of the above work on curled pieces, as they come out of a shredder, or\n"
                  "  learning to flatten pieces from the curled and flat pictures of each piece.\n") if has_curled else ""

    return f"""---
license: cdla-permissive-1.0
pretty_name: DocShred
size_categories:
- 10K<n<100K
task_categories:
- image-to-image
tags:
- document
- shredded-documents
- document-reconstruction
- jigsaw-puzzle
- synthetic
- doclaynet
configs:
{yaml_configs}
---

# DocShred: shredded document pages with their whole pages as targets

DocShred contains **{total_pages:,} real document pages, each shredded three ways**
(strip-cut, cross-cut and micro-cut), together with the whole sheet each set of pieces
came from and where every piece belongs on it. It is meant for training and testing
methods that put shredded documents back together.

The pages come from [DocLayNet](https://github.com/DS4SD/DocLayNet) (financial reports,
scientific articles, laws and regulations, government tenders, manuals and patents).
Each page is printed on a virtual A4 sheet, fed into a virtual shredder at a slightly
random angle, and cut like a real shredder cuts: shared, slightly wavy cut lines, torn
and slanted cross cuts, lightened cut edges with loose fibres. The same sheet is cut by
all three shredders, so the configurations can be compared page by page.
{curled_intro}
| Config | Cut | DIN 66399 | Pieces are | Pieces: train | validation | test | Pieces per page | Size |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

{f"All configurations together: {gb(total_bytes)}. " if has_curled else ""}Splits follow DocLayNet's own train / validation / test split, so **no document appears
in more than one split**: {pages['train']:,} / {pages['val']:,} / {pages['test']:,} pages.

## Loading

```python
from datasets import load_dataset
from PIL import Image

ds = load_dataset("USER/DocShred", "cross", split="validation", streaming=True)  # this dataset's Hub id
row = next(iter(ds))
row["target"]                    # the whole sheet, RGBA, transparent outside the paper
pieces = row["pieces"]           # in random order
print(len(pieces), pieces[0]["image"].size, pieces[0]["x"], pieces[0]["y"])

# Put the page back together from its pieces (flat configs):
page = Image.new("RGBA", (row["sheet_width"], row["sheet_height"]))
for p in pieces:
    page.alpha_composite(p["image"], (p["x"], p["y"]))
```
{curled_loading}
## Data fields

One row per page and configuration.

| Field | Type | Meaning |
|---|---|---|
| `page_id` | string | DocLayNet page hash (also the name of its PDF and JSON files in DocLayNet) |
| `doc_category` | string | financial_reports, scientific_articles, laws_and_regulations, government_tenders, manuals or patents |
| `collection` | string | DocLayNet sub-collection |
| `doc_name` | string | file name of the original document |
| `page_no` | int32 | page number in the original document |
| `text` | string | the page's text from DocLayNet's PDF text cells, one cell per line, in the order the PDF stores them; empty for scanned pages |
| `dpi` | int32 | resolution of every image ({dpi}) |
| `cut_width_mm`, `cut_length_mm` | float32 | cut size; `cut_length_mm` is null for strip-cut |
| `feed_angle_deg` | float32 | how far the sheet was turned as it went in, counter-clockwise; within ±{SKEW_DEG}° |
| `sheet_width`, `sheet_height` | int32 | size of `target` in pixels |
| `seed` | int64 | random seed of the page (taken from `page_id`), so every row can be regenerated exactly |
| `num_pieces` | int32 | number of pieces |
{curled_fields}| `target` | image (RGBA, {fmt}) | the printed sheet as it entered the shredder, turned by the feed angle; transparent outside the paper |
| `pieces` | list | the pieces, in random order |
| `pieces[].image` | image (RGBA, {fmt}) | one piece, transparent around the paper{"; in curled configs, the curled piece seen from above" if has_curled else ""} |
| `pieces[].x`, `pieces[].y` | int32 | where the (flat) piece's top-left corner lies on `target` |
| `pieces[].width`, `pieces[].height` | int32 | size of the flat piece{" (in curled configs the image has its own size)" if has_curled else ""} |
| `pieces[].column`, `pieces[].row` | int32 | blade gap and cross-cut row it came from, counted from 0 (row is always 0 for strips) |
| `pieces[].area_mm2` | float32 | paper area of the piece |

Neighbours share their cut lines exactly, so pieces fit together without gaps or
overlaps. Pasting every flat piece at its `x`, `y` gives back `target`, except for dust
(pieces under 1 mm² are dropped, as a real shredder loses them) and the cut edges, which
are lightened slightly the way torn paper fibres look.
{curled_section}
## Pages per category

| Category | train | validation | test |
|---|---|---|---|
{cat_rows}

## Possible uses

- Ordering strips (strip-cut reconstruction) and placing particles (cross- and micro-cut).
- Learning whether two pieces are neighbours, and on which side.
- Sorting pieces from several pages that were shredded together: mix rows.
- Judging a reconstruction by OCR against `text`, or by pixels against `target`.
{curled_use}
## How it was made

1. Each DocLayNet PDF page is rendered with PyMuPDF at {dpi} dpi onto an A4 sheet
   (210 × 297 mm), fitted like a printer does; landscape pages are turned upright.
2. The page is multiplied onto off-white paper (RGB 251, 250, 246) with a slow, faint
   tone variation (no pixel-level noise); toner never reaches pure black.
3. The sheet is turned by a random feed angle within ±{SKEW_DEG}°.
4. The blades sit at a random offset, so the edge pieces are partial. Each cut line
   wanders slowly (blade wobble, about 0.15 mm) and is rough at fibre scale (about
   0.05 mm). Cross cuts are torn by hooked blades: slanted up to ±8°, rougher, and
   staggered between columns.
5. Cut edges are lightened towards the paper colour and lose a few fibres; pieces
   smaller than 1 mm² are dropped as dust.
6. Pieces are stored upright, in random order.
{curled_steps}
Everything is generated by `code/shred.py` and `code/make_dataset.py` in this repository
(PyMuPDF 1.26.5, Pillow 11.3.0, NumPy 2.0.2). Each page's randomness comes only from its
`page_id`, so any row can be regenerated on its own. {f"{failed} page(s) could not be rendered and were left out." if failed else "Every page rendered."}

### Checks

Every flat piece of a sample of pages was pasted back onto a blank sheet and compared
with `target`:

| Config | Pages checked | Paper covered by pieces (worst) | (mean) | Largest pixel difference away from cut edges |
|---|---|---|---|---|
{check_rows}
{curled_checks}
## Limitations

- The shredding is simulated. {"Flat pieces are flat and clean; curled pieces are curled but clean." if has_curled else "Pieces are flat, clean and upright."}
  There is no crumpling, scanner or camera noise, blur, background or pile of
  overlapping pieces, and no pieces are lost apart from dust. Add these as
  augmentations to get closer to photographed or scanned shreds.
- Pieces are upright and seen from their printed side{" (curled pieces may show some of their back)" if has_curled else ""}; turn
  or flip them to make the task harder.
- All pages are printed on the same kind of paper, on one side, on A4.
- The text field comes from the PDF text layer, not from OCR, and is not in reading order.
- The documents are those of DocLayNet: business, legal, scientific and technical
  material, so other kinds (handwriting, receipts, letters) are not represented.

## Licence and attribution

DocShred is derived from DocLayNet and is shared under the same licence,
[CDLA-Permissive-1.0](https://cdla.dev/permissive-1-0/) (see `LICENSE`). If you share
this data you must include that licence. Please cite DocLayNet:

```bibtex
@inproceedings{{doclaynet2022,
  title     = {{DocLayNet: A Large Human-Annotated Dataset for Document-Layout Segmentation}},
  author    = {{Pfitzmann, Birgit and Auer, Christoph and Dolfi, Michele and Nassar, Ahmed S. and Staar, Peter W. J.}},
  booktitle = {{Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining}},
  pages     = {{3743--3751}},
  year      = {{2022}},
  doi       = {{10.1145/3534678.3539043}}
}}
```

Dataset version {VERSION}.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["index", "sample", "run", "curl", "check", "card"])
    ap.add_argument("--doclaynet", default="raw", help="folder with COCO/, PDF/ and JSON/ from DocLayNet")
    ap.add_argument("--out", default="out", help="dataset folder")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--nice", type=int, default=10, help="lower the workers' priority on a shared machine")
    ap.add_argument("-n", type=int, default=40, help="pages for `sample`")
    ap.add_argument("--files", type=int, default=6, help="shards per config for `check`")
    ap.add_argument("--license-file", default="LICENSE.cdla", help="CDLA-Permissive-1.0 text, copied in by `card`")
    args = ap.parse_args()
    {"index": cmd_index, "sample": cmd_sample, "run": cmd_run, "curl": cmd_curl,
     "check": cmd_check, "card": cmd_card}[args.command](args)


if __name__ == "__main__":
    main()
