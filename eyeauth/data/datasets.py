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

"""Index loading, person-disjoint splits and torch datasets."""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from eyeauth.data.augment import student_view, to_tensor_input
from eyeauth.data.prep import load_index
from eyeauth.geometry import face_from_loose
from eyeauth.paths import PREP


def kps_of(row) -> np.ndarray:
    return np.array([float(row[f"k{i}"]) for i in range(10)], np.float32).reshape(5, 2)


def load_rows(source: str) -> list[dict]:
    rows = load_index(source)
    for r in rows:
        r["source"] = source
        r["path"] = str(PREP / source / "imgs" / f"{r['id']}.jpg")
    # a worker killed between writing the crop and the index can leave a row without its image: drop it
    rows = [r for r in rows if os.path.exists(r["path"])]
    return sorted(rows, key=lambda r: r["id"])


def celeba_splits(rows: list[dict]) -> dict[str, list[dict]]:
    """CelebA's own partition, made strictly person-disjoint: an identity belongs to test if it has any test
    image, else to valid if it has any valid image, else to train."""
    by_split = {"train": set(), "valid": set(), "test": set()}
    for r in rows:
        by_split[r["split"]].add(r["identity"])
    test_ids = by_split["test"]
    valid_ids = by_split["valid"] - test_ids
    out = {"train": [], "valid": [], "test": []}
    for r in rows:
        i = r["identity"]
        out["test" if i in test_ids else "valid" if i in valid_ids else "train"].append(r)
    return out


def read_loose(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


class TeacherFaces(Dataset):
    """Clean 112x112 aligned faces (teacher input), plus the horizontal flip."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        face = face_from_loose(read_loose(self.rows[i]["path"]))
        return torch.from_numpy(to_tensor_input(face)), torch.from_numpy(to_tensor_input(face[:, ::-1]))


class EyeBands(Dataset):
    """Student inputs. In training mode returns (band, teacher_target, label) with augmentation;
    in eval mode returns (band, flipped band)."""

    def __init__(self, rows, train: bool, targets: np.ndarray | None = None, labels: np.ndarray | None = None, seed: int = 0):
        self.rows, self.train, self.targets, self.labels, self.seed = rows, train, targets, labels, seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        loose = read_loose(r["path"])
        if not self.train:
            band = student_view(loose, kps_of(r), None, False)
            return torch.from_numpy(to_tensor_input(band)), torch.from_numpy(to_tensor_input(band[:, ::-1]))
        rng = np.random.default_rng((self.seed, self.epoch, i))
        band = student_view(loose, kps_of(r), rng, True)
        return (torch.from_numpy(to_tensor_input(band)), torch.from_numpy(self.targets[i]),
                torch.tensor(int(self.labels[i]), dtype=torch.long))
