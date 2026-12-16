"""Tiling of the PANDA training slides into the pre-tiled folder read by data_index.py.

Source: the Kaggle competition "prostate-cancer-grade-assessment" (train.csv, train_images/<image_id>.tiff).
Each slide is read with OpenSlide at pyramid level 1 (4x downsampled from the full resolution) and cut into
TILE x TILE tiles on a grid anchored at the top-left corner, with the tile origins at every multiple of TILE
smaller than the level-1 width and height. A tile with level-1 origin (x, y) is read with
read_region((4 * x, 4 * y), 1, (TILE, TILE)); read_region fills the part of an overhanging tile outside the
slide with black. In slides whose level-1 dimensions are not exactly a quarter of the level-0 dimensions
(downsample 4.0002 to 4.0006, Radboudumc scanner) this location maps to a fractional level-1 offset and OpenSlide
resamples the tile. The arithmetic of this resampling depends on the processor: on x86-64, the architecture of
the original run, the regenerated files are byte-identical to the paper's; on an ARM processor about one per cent
of the tile files of these slides differ in a few pixel values, although the tile set is the same. Tiles are
visited in row-major
order (rows from top to bottom, tiles from left to right within a row); a tile is discarded when more than
WHITE_MAX of its pixels are brighter than WHITE_LEVEL in grayscale (Pillow mode "L"); the first MAX_TILES tiles
that pass are kept. Tiles are written as JPEG (quality JPEG_QUALITY, 4:2:0 chroma subsampling, Pillow defaults):

  <DATASET_DIR>/PANDA_TILED_TIFF/<isup_grade>/<image_id>_<x>_<y>.jpg

x, y are the top-left corner of the tile in level-1 pixels; isup_grade is the slide label from train.csv.
These are the conventions of the folder used for the paper; pipeline/verify_tiles.py checks a regenerated
folder against the released per-tile MD5 list. A rerun skips slides already marked done in <out>_done/.

Usage: python pipeline/tile_panda.py [--src DIR] [--out DIR] [--workers 8]
"""
import argparse
import csv
import io
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import openslide
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASET_DIR, atomic_write_bytes  # noqa: E402

TILE = 256
LEVEL = 1
WHITE_LEVEL = 230
WHITE_MAX = 0.60
MAX_TILES = 100
JPEG_QUALITY = 90

PANDA_SRC = os.path.join(DATASET_DIR, "PANDA")
PANDA_OUT = os.path.join(DATASET_DIR, "PANDA_TILED_TIFF")


def tile_slide(path, tile=TILE, level=LEVEL, white_level=WHITE_LEVEL, white_max=WHITE_MAX, max_tiles=MAX_TILES):
    """Returns a list of (x, y, PIL RGB tile) in row-major order, at most max_tiles."""
    slide = openslide.OpenSlide(path)
    w, h = slide.level_dimensions[level]
    f = round(slide.level_downsamples[level])  # nominal downsample (4): level-0 location of a tile origin is 4 * (x, y)
    out = []
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            t = slide.read_region((x * f, y * f), level, (tile, tile)).convert("RGB")
            if (np.asarray(t.convert("L")) > white_level).mean() > white_max:
                continue
            out.append((x, y, t))
            if len(out) >= max_tiles:
                slide.close()
                return out
    slide.close()
    return out


def process(job):
    src, out_dir, image_id, done_dir = job
    marker = os.path.join(done_dir, image_id)
    if os.path.exists(marker):
        return image_id, -1
    tiles = tile_slide(src)
    for x, y, t in tiles:
        buf = io.BytesIO()
        t.save(buf, format="JPEG", quality=JPEG_QUALITY)
        atomic_write_bytes(os.path.join(out_dir, f"{image_id}_{x}_{y}.jpg"), buf.getvalue())
    atomic_write_bytes(marker, str(len(tiles)).encode())
    return image_id, len(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=PANDA_SRC, help="folder with train.csv and train_images/")
    ap.add_argument("--out", default=PANDA_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-present", action="store_true", help="skip slides whose source file is missing")
    a = ap.parse_args()
    done_dir = a.out.rstrip("/") + "_done"
    os.makedirs(done_dir, exist_ok=True)
    jobs = []
    with open(os.path.join(a.src, "train.csv"), newline="") as f:
        for row in csv.DictReader(f):
            src = os.path.join(a.src, "train_images", row["image_id"] + ".tiff")
            jobs.append((src, os.path.join(a.out, row["isup_grade"]), row["image_id"], done_dir))
    missing = [j for j in jobs if not os.path.exists(j[0])]
    if missing and not a.only_present:
        sys.exit(f"{len(missing)} slides not found, e.g. {missing[0][0]}")
    jobs = [j for j in jobs if os.path.exists(j[0])]
    t0 = time.time()
    n_tiles = n_done = 0
    with Pool(a.workers) as pool:
        for i, (image_id, n) in enumerate(pool.imap_unordered(process, jobs), 1):
            if n >= 0:
                n_tiles += n
                n_done += 1
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} slides, {n_done} tiled now ({n_tiles} tiles), {time.time() - t0:.0f}s", flush=True)
    print(f"done: {len(jobs)} slides")


if __name__ == "__main__":
    main()
