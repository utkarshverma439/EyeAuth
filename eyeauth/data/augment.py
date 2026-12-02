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

"""Augmentations that make the eye-band student robust to webcam conditions.

All work on uint8 BGR images. `student_view` builds one augmented student input from a cached loose crop.
"""
from __future__ import annotations

import cv2
import numpy as np

from eyeauth.geometry import BAND_BOTTOM, BAND_TOP, FILL_VALUE, eye_band_from_eyes


def jitter_eyes(left, right, rng: np.random.Generator, sigma: float = 1.5):
    """Independent eye-point noise: small shift, scale and in-plane rotation (landmark error, head roll)."""
    shift = rng.normal(0, sigma, 2)
    return (np.asarray(left) + shift + rng.normal(0, sigma / 2, 2),
            np.asarray(right) + shift + rng.normal(0, sigma / 2, 2))


def photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    if rng.random() < 0.8:  # brightness / contrast
        out = out * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)
    if rng.random() < 0.3:  # colour cast (white balance)
        out = out * rng.uniform(0.85, 1.15, 3)[None, None, :]
    out = np.clip(out, 0, 255)
    if rng.random() < 0.3:  # gamma
        out = 255.0 * (out / 255.0) ** rng.uniform(0.6, 1.6)
    out = out.astype(np.uint8)
    if rng.random() < 0.1:
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return out


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    if rng.random() < 0.4:  # low resolution
        f = rng.uniform(0.25, 0.7)
        small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.25:  # defocus blur
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.15:  # motion blur
        k = int(rng.integers(3, 8))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kern = cv2.warpAffine(kern, rot, (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    if rng.random() < 0.3:  # sensor noise
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(2, 10), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:  # JPEG
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 91))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def student_view(loose: np.ndarray, kps: np.ndarray, rng: np.random.Generator | None, train: bool) -> np.ndarray:
    """Eye band (112x112, grey outside the band) from a loose crop. Training adds the augmentations above,
    random band limits (forehead/hair/cheeks blanked by different amounts) and a horizontal flip."""
    if not train:
        return eye_band_from_eyes(loose, kps[0], kps[1])
    le, re = jitter_eyes(kps[0], kps[1], rng)
    top = int(rng.integers(BAND_TOP - 6, BAND_TOP + 7))
    bottom = int(rng.integers(BAND_BOTTOM - 6, BAND_BOTTOM + 7))
    img = photometric(loose, rng)
    img = degrade(img, rng)
    band = eye_band_from_eyes(img, le, re, top, bottom)
    if rng.random() < 0.15:  # partial occlusion inside the band (glasses frame / hair strand / glare)
        x0 = int(rng.integers(0, 100)); w = int(rng.integers(6, 24))
        band[top:bottom, x0:x0 + w] = FILL_VALUE if rng.random() < 0.5 else int(rng.integers(0, 256))
    if rng.random() < 0.5:
        band = band[:, ::-1].copy()
    return band


def to_tensor_input(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> RGB float32 3xHxW in [-1, 1] (AdaFace / EdgeFace convention)."""
    rgb = img_bgr[..., ::-1].astype(np.float32)
    return ((rgb / 255.0 - 0.5) / 0.5).transpose(2, 0, 1).copy()
