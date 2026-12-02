# Copyright 2026 Utkarsh Verma
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Detect faces once and cache 160x160 loosely aligned crops plus 5 key points.

Sources:
  celeba  flwrlabs/celeba parquet shards (identity = celeb_id, split = shard prefix train/valid/test)
  lfw     logasja/lfw parquet (all 13,233 original LFW images; identity = person name, split = 'lfw')
  eyes    human-eyes-dataset/original (no identity; split = 'distill' only)

Output: .cache/prep/<source>/imgs/<id>.jpg and .cache/prep/<source>/index*.csv (one per worker part)
Usage:  python -m eyeauth.data.prep celeba|lfw|eyes
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from eyeauth.detection import make_detector, pick_face
from eyeauth.geometry import loose_align
from eyeauth.paths import CACHE, EYES_DATASET, PREP

FIELDS = ["id", "identity", "split", "det_score"] + [f"k{i}" for i in range(10)]


def load_index(source: str) -> list[dict]:
    rows = []
    for p in sorted((PREP / source).glob("index*.csv")):
        with open(p) as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def iter_celeba(splits=("test", "valid", "train")):
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(CACHE / "celeba" / "**" / "*.parquet"), recursive=True))
    order = {s: i for i, s in enumerate(splits)}
    files = sorted((f for f in files if Path(f).name.split("-")[0] in order), key=lambda f: (order[Path(f).name.split("-")[0]], f))
    for f in files:
        split = Path(f).name.split("-")[0]  # train / valid / test
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=256, columns=["image", "celeb_id"]):
            d = batch.to_pydict()
            for img, cid in zip(d["image"], d["celeb_id"]):
                name = Path(img["path"]).stem
                yield f"{split}_{name}", str(cid), split, img["bytes"]


def iter_lfw():
    import pyarrow.parquet as pq

    f = CACHE / "lfw" / "hf" / "data" / "train-00000-of-00001.parquet"
    if not f.exists():
        sys.exit("LFW not downloaded; run eyeauth.data.download first")
    for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["image"]):
        for img in batch.to_pydict()["image"]:
            stem = Path(img["path"]).stem          # e.g. Roy_Moore_0004
            yield stem, stem.rsplit("_", 1)[0], "lfw", img["bytes"]


def iter_eyes():
    for p in sorted((EYES_DATASET / "original").glob("*.jpg")):
        yield p.stem, "", "distill", p.read_bytes()


SOURCES = {"celeba": iter_celeba, "lfw": iter_lfw, "eyes": iter_eyes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=SOURCES)
    ap.add_argument("--det-size", type=int, default=320)
    ap.add_argument("--part", type=int, default=0, help="this worker's part (0-based)")
    ap.add_argument("--parts", type=int, default=1, help="number of parallel workers")
    ap.add_argument("--splits", default="test,valid,train", help="celeba only: which splits, in this order")
    ap.add_argument("--threads", type=int, default=0, help="onnxruntime threads per worker (0 = default)")
    args = ap.parse_args()

    out = PREP / args.source
    (out / "imgs").mkdir(parents=True, exist_ok=True)
    index_path = out / (f"index.part{args.part}.csv" if args.parts > 1 else "index.csv")
    done = set()
    if index_path.exists():
        with open(index_path) as fh:
            done = {r["id"] for r in csv.DictReader(fh)}
    det = make_detector(args.det_size, args.threads or None)
    new_file = not index_path.exists()
    missed = 0
    with open(index_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n, (uid, ident, split, data) in enumerate(tqdm((SOURCES[args.source](tuple(args.splits.split(","))) if args.source == "celeba" else SOURCES[args.source]()), desc=args.source, mininterval=30)):
            if n % args.parts != args.part or uid in done:
                continue
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                missed += 1
                continue
            face = pick_face(det.get(img), img.shape)
            if face is None or face.kps is None:
                missed += 1
                continue
            crop, kps = loose_align(img, face.kps.astype(np.float32))
            cv2.imwrite(str(out / "imgs" / f"{uid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            row = {"id": uid, "identity": ident, "split": split, "det_score": f"{face.det_score:.3f}"}
            row.update({f"k{i}": f"{v:.2f}" for i, v in enumerate(kps.reshape(-1))})
            w.writerow(row)
    print(f"{args.source}: no face / unreadable = {missed}")


if __name__ == "__main__":
    main()
