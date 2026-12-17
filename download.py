#!/usr/bin/env python3
"""Download parts of DocShred and its trained models from Hugging Face (nothing large is stored in this repository).

  python download.py list
  python download.py data  --configs strip strip_curled --splits test [--files 2] [--out data]
  python download.py model dinov3 cross/jepa_s_ft_long [--out models]
  python download.py model vlm-judge strip

`data` keeps the dataset's layout (out/<config>/<split>-NNNNN-of-NNNNN.parquet), which is what the training and
evaluation code reads: set DOCSHRED_DATA to the folder. `model` also fetches the `shredbench` code the model loads with.
Needs: pip install huggingface_hub
"""
import argparse
import sys

from huggingface_hub import HfApi, snapshot_download

OWNER = "kishor1123"
DATASET = f"{OWNER}/DocShred"
MODELS = {"dinov3": "docshred-dinov3", "convnextv2": "docshred-convnextv2", "cnn": "docshred-cnn", "vlm-judge": "docshred-vlm-judge"}
CONFIGS = ("strip", "strip_curled", "cross", "cross_curled", "micro", "micro_curled")
SPLITS = {"train": "train", "validation": "val", "val": "val", "test": "test"}
api = HfApi()


def data_files(config, split):
    prefix = f"data/{config}/{SPLITS[split]}-"
    files = api.list_repo_tree(DATASET, repo_type="dataset", path_in_repo=f"data/{config}")
    return sorted((f for f in files if f.path.startswith(prefix)), key=lambda f: f.path)


def model_folders(repo):
    """Each model folder (with its size): <shredder>/<model> in the vision repositories, <shredder> in the judge's."""
    size = {}
    for f in api.list_repo_tree(f"{OWNER}/{repo}", recursive=True):
        parts = f.path.split("/")
        if getattr(f, "size", None) is None or parts[0] not in ("strip", "cross", "micro"):
            continue
        key = parts[0] if repo == "docshred-vlm-judge" else "/".join(parts[:2])
        if len(parts) > (1 if repo == "docshred-vlm-judge" else 2):
            size[key] = size.get(key, 0) + f.size
    return size


def cmd_list(_):
    print(f"Dataset {DATASET}  (python download.py data --configs CONFIG --splits SPLIT)")
    for c in CONFIGS:
        n = {s: len(data_files(c, s)) for s in ("train", "validation", "test")}
        print(f"  {c:14s} files: " + ", ".join(f"{k} {v}" for k, v in n.items()))
    for short, repo in MODELS.items():
        print(f"\nModels {OWNER}/{repo}  (python download.py model {short} FOLDER)")
        for k, v in sorted(model_folders(repo).items()):
            print(f"  {k:28s} {v / 1e6:7.0f} MB")


def cmd_data(a):
    want = []
    for c in a.configs:
        for s in a.splits:
            files = data_files(c, s)
            if not files:
                sys.exit(f"no files for {c} / {s}")
            want += files[: a.files or None]
    gb = sum(f.size for f in want) / 1e9
    print(f"{len(want)} files, {gb:.1f} GB -> {a.out}/", flush=True)
    if gb > 50 and not a.yes:
        sys.exit("more than 50 GB: add --yes to go ahead, or --files N to take only the first N files of each split")
    path = snapshot_download(DATASET, repo_type="dataset", allow_patterns=[f.path for f in want], local_dir=a.out + "_hf")
    # the Hub keeps the data/ prefix; move it out of the way so DOCSHRED_DATA can point at --out directly
    import os, shutil
    for f in want:
        dst = os.path.join(a.out, f.path.split("/", 1)[1])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(os.path.join(path, f.path), dst)
    shutil.rmtree(path, ignore_errors=True)
    print(f"done: export DOCSHRED_DATA={os.path.abspath(a.out)}")


def cmd_model(a):
    repo = MODELS[a.repo]
    folders = model_folders(repo)
    if a.folder not in folders:
        sys.exit(f"{a.folder} is not in {OWNER}/{repo}; one of: " + ", ".join(sorted(folders)))
    extra = ["vlm_judge.py"] if a.repo == "vlm-judge" else []
    path = snapshot_download(f"{OWNER}/{repo}", allow_patterns=[f"{a.folder}/*", f"{a.folder}/**", "shredbench/*", *extra],
                             local_dir=f"{a.out}/{repo}")
    print(f"done: {path}/{a.folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="what can be downloaded")
    d = sub.add_parser("data", help="dataset files")
    d.add_argument("--configs", nargs="+", required=True, choices=CONFIGS)
    d.add_argument("--splits", nargs="+", default=["test"], choices=sorted(SPLITS))
    d.add_argument("--files", type=int, default=0, help="only the first N files of each split (0: all)")
    d.add_argument("--out", default="data")
    d.add_argument("--yes", action="store_true", help="allow more than 50 GB")
    m = sub.add_parser("model", help="one trained model")
    m.add_argument("repo", choices=sorted(MODELS))
    m.add_argument("folder", help="e.g. cross/jepa_s_ft_long, or strip for the VLM judge")
    m.add_argument("--out", default="models")
    a = ap.parse_args()
    {"list": cmd_list, "data": cmd_data, "model": cmd_model}[a.cmd](a)


if __name__ == "__main__":
    main()
