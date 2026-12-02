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
#
# ARCFACE_DST is the standard 5-point 112x112 alignment template published with InsightFace (MIT-licensed code,
# InsightFace Contributors); see THIRD_PARTY_NOTICES.md.

"""Face and eye-band geometry shared by training and inference.

Coordinates follow the InsightFace/ArcFace 112x112 template. eyeauth/inference.py keeps a dependency-free copy of
`eye_band_from_eyes`; tests/test_inference.py checks that both copies give the same pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

# ArcFace 5-point template for a 112x112 crop: left eye, right eye, nose, mouth left, mouth right
# (left/right as seen in the image).
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
FACE_SIZE = 112
# Loose crop: the 112 template centred in a 160x160 canvas, leaving margin for geometric jitter.
LOOSE_SIZE = 160
LOOSE_OFFSET = (LOOSE_SIZE - FACE_SIZE) // 2  # 24
# Eye band kept for the student (rows of the 112 crop); everything else is filled with mid grey.
BAND_TOP = 30
BAND_BOTTOM = 74
FILL_VALUE = 128


def similarity_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (rotation, uniform scale, translation) mapping src -> dst.

    Umeyama without reflection; works for 2 or more points. Returns a 2x3 float32 matrix.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    var_s = (s ** 2).sum() / len(src)
    if var_s < 1e-12:
        raise ValueError("degenerate points")
    cov = d.T @ s / len(src)
    u, sig, vt = np.linalg.svd(cov)
    sign = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    r = u @ np.diag(sign) @ vt
    scale = (sig * sign).sum() / var_s
    t = mu_d - scale * r @ mu_s
    return np.hstack([scale * r, t[:, None]]).astype(np.float32)


def loose_align(image: np.ndarray, kps5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """5-point align into the 160x160 loose crop. Returns (crop, kps5 in crop coordinates)."""
    m = similarity_from_points(kps5, ARCFACE_DST + LOOSE_OFFSET)
    crop = cv2.warpAffine(image, m, (LOOSE_SIZE, LOOSE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    kps = np.hstack([kps5, np.ones((5, 1), np.float32)]) @ m.T
    return crop, kps.astype(np.float32)


def face_from_loose(loose: np.ndarray) -> np.ndarray:
    """The standard 112x112 aligned face (teacher input) is the centre of the loose crop."""
    o = LOOSE_OFFSET
    return loose[o:o + FACE_SIZE, o:o + FACE_SIZE]


def eye_band_from_eyes(image: np.ndarray, left_eye, right_eye, top: int = BAND_TOP, bottom: int = BAND_BOTTOM) -> np.ndarray:
    """Student input: align on the two eye centres only (mouth/nose may be covered), keep the eye band.

    Returns a 112x112x3 uint8 image in the ArcFace frame where rows outside [top, bottom) are FILL_VALUE.
    """
    src = np.array([left_eye, right_eye], dtype=np.float32)
    m = similarity_from_points(src, ARCFACE_DST[:2])
    out = cv2.warpAffine(image, m, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[:top] = FILL_VALUE
    out[bottom:] = FILL_VALUE
    return out
