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

"""Precompute teacher (full-face, flip-averaged) embeddings once; training reads them from disk.

Usage: python -m eyeauth.teacher_cache --teacher adaface|edgeface
Writes .cache/teacher/<teacher>.npz with ids and embeddings for CelebA train rows + human-eyes-dataset rows.
"""
from __future__ import annotations

import argparse

import numpy as np

from eyeauth.data.datasets import celeba_splits, load_rows
from eyeauth.embed import embed_faces
from eyeauth.models.backbones import BACKBONES
from eyeauth.paths import CACHE


def training_rows() -> list[dict]:
    """CelebA train identities (labelled) + human-eyes-dataset images (no identity, distillation only)."""
    return celeba_splits(load_rows("celeba"))["train"] + load_rows("eyes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["adaface", "edgeface"], required=True)
    args = ap.parse_args()
    rows = training_rows()
    model = BACKBONES[args.teacher]()
    emb = embed_faces(model, rows)
    (CACHE / "teacher").mkdir(exist_ok=True)
    np.savez(CACHE / "teacher" / f"{args.teacher}.npz", ids=np.array([r["id"] for r in rows]), emb=emb.astype(np.float32))
    print(f"{args.teacher}: {len(rows)} embeddings")


if __name__ == "__main__":
    main()
