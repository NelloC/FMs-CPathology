"""Check a regenerated pre-tiled folder against the tile list used for the paper.

verification/tiles_<dataset>.csv.gz is the tile index of the run reported in the paper (the output of
pipeline/tissue.py): for every tile written by the tiling scripts, its path relative to the data root, its
tissue fraction and the MD5 of the file. This script maps those paths onto a regenerated folder and reports:
  * tiles of the reference list that are missing from the regenerated folder, and files present in the
    regenerated folder that are not in the reference list (the tile sets must be identical);
  * tiles whose file MD5 matches (bit-identical files);
  * for tiles whose MD5 differs, whether the decoded pixels are identical (then only the container differs).

Usage: python pipeline/verify_tiles.py bach   --dir <regenerated BACH tile folder>
       python pipeline/verify_tiles.py hubmap --dir <regenerated HuBMAP tile folder>
       python pipeline/verify_tiles.py panda  --dir <regenerated PANDA tile folder>
--dir is relative to the data root unless absolute; it must point at the folder that replaces
dataset/BACH/TILED_TIFF, dataset/HUBMAP_TILED_TIFF or dataset/PANDA_TILED_TIFF respectively. When the paper's
tiles are not present under the data root, only the MD5 comparison is made (pixel comparison skipped).
"""
import argparse
import hashlib
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE_DIR, CODE_DIR  # noqa: E402

ROOTS = {"bach": "dataset/BACH/TILED_TIFF", "hubmap": "dataset/HUBMAP_TILED_TIFF", "panda": "dataset/PANDA_TILED_TIFF"}


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def same_pixels(pair):
    a, b = pair
    with Image.open(a) as ia, Image.open(b) as ib:
        return np.array_equal(np.asarray(ia.convert("RGB")), np.asarray(ib.convert("RGB")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(ROOTS))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stems", default=None,
                    help="file with one source stem (slide or image id) per line: restrict the check to these")
    a = ap.parse_args()
    new_root = a.dir if os.path.isabs(a.dir) else os.path.join(BASE_DIR, a.dir)
    ref = pd.read_csv(os.path.join(CODE_DIR, "verification", f"tiles_{a.dataset}.csv.gz"))
    old_root = ROOTS[a.dataset]
    ref["rel"] = ref["path"].str.slice(len(old_root) + 1)
    if a.stems:
        stems = set(open(a.stems).read().split())
        ref = ref[ref["rel"].map(lambda r: os.path.basename(r).split("_")[0]).isin(stems)]
        print(f"restricted to {len(stems)} source stems")
    ref_set = set(ref["rel"])
    new_set = set()
    for d, _, files in os.walk(new_root):
        for f in files:
            new_set.add(os.path.relpath(os.path.join(d, f), new_root))
    missing = sorted(ref_set - new_set)
    extra = sorted(new_set - ref_set)
    print(f"reference tiles {len(ref_set)}, regenerated files {len(new_set)}")
    print(f"missing from regenerated: {len(missing)}" + (f", e.g. {missing[:3]}" if missing else ""))
    print(f"not in reference: {len(extra)}" + (f", e.g. {extra[:3]}" if extra else ""))
    common = ref[ref["rel"].isin(new_set)]
    with Pool(a.workers) as pool:
        new_md5 = pool.map(md5_file, [os.path.join(new_root, r) for r in common["rel"]], chunksize=64)
    match = np.array(new_md5) == common["md5"].values
    print(f"MD5 identical: {int(match.sum())} / {len(common)}")
    if not match.all() and os.path.isdir(os.path.join(BASE_DIR, old_root)):
        diff = common[~match]
        pairs = [(os.path.join(BASE_DIR, p), os.path.join(new_root, r)) for p, r in zip(diff["path"], diff["rel"])]
        with Pool(a.workers) as pool:
            px = pool.map(same_pixels, pairs, chunksize=64)
        print(f"MD5 different but pixels identical: {sum(px)} / {len(diff)}")
        bad = [r for r, ok in zip(diff["rel"], px) if not ok]
        print(f"pixels differ: {len(bad)}" + (f", e.g. {bad[:3]}" if bad else ""))
    ok = not missing and not extra and match.all()
    print("RESULT:", "identical" if ok else "differences found")


if __name__ == "__main__":
    main()
