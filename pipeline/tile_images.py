"""Tiling of the BACH and HuBMAP source images into the pre-tiled folders read by data_index.py.

Both datasets are released as RGB images of a few thousand pixels per side (BACH: 2048 x 1536 TIFF microscopy
images, four classes; HuBMAP: the training images of the 2022 "HuBMAP + HPA - Hacking the Human Body" Kaggle
competition, one organ label per image). Each image is cut into non-overlapping TILE x TILE tiles on a grid
anchored at the top-left corner; the partial strip at the right and bottom edges (< TILE px) is dropped.
A tile is discarded when more than WHITE_MAX of its pixels are brighter than WHITE_LEVEL in grayscale
(Pillow mode "L", ITU-R 601-2 luma). The remaining tiles are written as uncompressed RGB TIFF:

  BACH:   <DATASET_DIR>/BACH/TILED_TIFF/<label>/<stem>_<x>_<y>.tiff   label 0..3 = normal, benign, in_situ,
          invasive, taken from microscopy_ground_truth.csv; stem = source file name without extension (n001, ...)
  HuBMAP: <DATASET_DIR>/HUBMAP_TILED_TIFF/<organ>/<id>_<x>_<y>.tiff   organ from train.csv (kidney, ...)

x, y are the top-left corner of the tile in source-image pixels. These are the conventions of the folders used
for the paper; pipeline/verify_tiles.py checks a regenerated folder against the released per-tile MD5 list.

Usage:
  python pipeline/tile_images.py bach   [--src DIR]   DIR = ICIAR2018_BACH_Challenge/Photos (default below)
  python pipeline/tile_images.py hubmap [--src DIR]   DIR = Kaggle competition folder with train.csv, train_images/
"""
import argparse
import csv
import io
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASET_DIR, atomic_write_bytes  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

TILE = 256
WHITE_LEVEL = 230   # grayscale value above which a pixel counts as background
WHITE_MAX = 0.90    # tiles with a larger fraction of background pixels are discarded

BACH_CLASSES = {"normal": 0, "benign": 1, "insitu": 2, "invasive": 3}
BACH_SRC = os.path.join(DATASET_DIR, "BACH", "ICIAR2018_BACH_Challenge", "Photos")
BACH_OUT = os.path.join(DATASET_DIR, "BACH", "TILED_TIFF")
HUBMAP_SRC = os.path.join(DATASET_DIR, "HUBMAP")
HUBMAP_OUT = os.path.join(DATASET_DIR, "HUBMAP_TILED_TIFF")


def cut(img, tile=TILE, white_level=WHITE_LEVEL, white_max=WHITE_MAX):
    """img: PIL image. Returns a list of (x, y, uint8 RGB tile array) for the tiles that pass the filter."""
    rgb = np.asarray(img.convert("RGB"))
    gray = np.asarray(img.convert("L"))
    h, w = gray.shape
    out = []
    for y in range(0, h - tile + 1, tile):
        for x in range(0, w - tile + 1, tile):
            if (gray[y:y + tile, x:x + tile] > white_level).mean() > white_max:
                continue
            out.append((x, y, rgb[y:y + tile, x:x + tile]))
    return out


def save_tiff(path, arr):
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, format="TIFF")
    atomic_write_bytes(path, buf.getvalue())


def process(job):
    src, out_dir, stem = job
    with Image.open(src) as im:
        tiles = cut(im)
    for x, y, a in tiles:
        save_tiff(os.path.join(out_dir, f"{stem}_{x}_{y}.tiff"), a)
    return stem, len(tiles)


def bach_jobs(src, out):
    gt = os.path.join(src, "microscopy_ground_truth.csv")
    jobs = []
    with open(gt, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].lower().endswith(".tif"):
                continue
            name, cls = row[0].strip(), row[1].strip()
            label = BACH_CLASSES[cls.lower().replace(" ", "").replace("_", "")]
            folder = {"normal": "Normal", "benign": "Benign", "insitu": "InSitu", "invasive": "Invasive"}[
                cls.lower().replace(" ", "").replace("_", "")]
            jobs.append((os.path.join(src, folder, name), os.path.join(out, str(label)), os.path.splitext(name)[0]))
    return jobs


def hubmap_jobs(src, out):
    jobs = []
    csv.field_size_limit(sys.maxsize)  # train.csv carries the run-length encoded masks as long text fields
    with open(os.path.join(src, "train.csv"), newline="") as f:
        for row in csv.DictReader(f):
            img_id = str(row["id"])
            jobs.append((os.path.join(src, "train_images", img_id + ".tiff"), os.path.join(out, row["organ"]), img_id))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["bach", "hubmap"])
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.dataset == "bach":
        jobs = bach_jobs(a.src or BACH_SRC, a.out or BACH_OUT)
    else:
        jobs = hubmap_jobs(a.src or HUBMAP_SRC, a.out or HUBMAP_OUT)
    missing = [j[0] for j in jobs if not os.path.exists(j[0])]
    if missing:
        sys.exit(f"{len(missing)} source images not found, e.g. {missing[0]}")
    t0 = time.time()
    n_tiles = 0
    with Pool(a.workers) as pool:
        for i, (stem, n) in enumerate(pool.imap_unordered(process, jobs), 1):
            n_tiles += n
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} images, {n_tiles} tiles, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {len(jobs)} images, {n_tiles} tiles")


if __name__ == "__main__":
    main()
