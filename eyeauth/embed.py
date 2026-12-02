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

"""Batch embedding helpers for teachers (full face) and students (eye band), with flip averaging."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eyeauth.data.datasets import EyeBands, TeacherFaces


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def _run(model, ds, flip: bool, batch: int, workers: int) -> np.ndarray:
    dev = device()
    model = model.to(dev).eval()
    out = []
    for x, xf in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        e = F.normalize(model(x.to(dev)), dim=-1)
        if flip:
            e = F.normalize(e + F.normalize(model(xf.to(dev)), dim=-1), dim=-1)
        out.append(e.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def embed_faces(model, rows, flip: bool = True, batch: int = 128, workers: int = 4) -> np.ndarray:
    return _run(model, TeacherFaces(rows), flip, batch, workers)


def embed_eyes(model, rows, flip: bool = True, batch: int = 128, workers: int = 4) -> np.ndarray:
    return _run(model, EyeBands(rows, train=False), flip, batch, workers)
