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
# Uses the MiniFASNet anti-spoofing models from Silent-Face-Anti-Spoofing (Minivision, Apache License 2.0,
# https://github.com/minivision-ai/Silent-Face-Anti-Spoofing). The model files are not part of this repository;
# see models/README.md and THIRD_PARTY_NOTICES.md.

"""Passive liveness: is the face in the frame a real person in front of the camera (not a photo or a screen)?

Runs the MiniFASNet models found in models/liveness/ (or EYEAUTH_LIVENESS_DIR). Each model crops the face at the
scale encoded in its file name (e.g. "2.7_80x80_MiniFASNetV2.onnx" -> 2.7), resizes to 80x80 (BGR, 0-255) and
returns softmax probabilities; class 1 is "real". The final score is the mean over models.

Fail-closed: if no model can be loaded, `LivenessChecker` raises at start-up; it never silently passes faces.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

LIVENESS_DIR = Path(__file__).resolve().parents[2] / "models" / "liveness"


def crop_scale(file_name: str, default: float = 2.7) -> float:
    head = file_name.split("_", 1)[0]
    if file_name.startswith("4_0_0"):
        return 4.0
    try:
        return float(head)
    except ValueError:
        return default


def face_crop(frame: np.ndarray, bbox_xyxy, scale: float, size: int = 80) -> np.ndarray:
    """Square-ish crop around the face box enlarged by `scale` (clamped to the frame), resized to size x size."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    s = min((h - 1) / bh, (w - 1) / bw, scale)
    cx, cy = x1 + bw / 2, y1 + bh / 2
    nw, nh = bw * s, bh * s
    l, t = max(0, int(cx - nw / 2)), max(0, int(cy - nh / 2))
    r, b = min(w, int(cx + nw / 2)), min(h, int(cy + nh / 2))
    crop = frame[t:b, l:r]
    if crop.size == 0:
        crop = frame
    return cv2.resize(crop, (size, size))


class LivenessChecker:
    def __init__(self, model_dir: str | Path | None = None, threads: int = 1):
        import onnxruntime as ort

        d = Path(model_dir or os.environ.get("EYEAUTH_LIVENESS_DIR") or LIVENESS_DIR)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.models = []
        for f in sorted(d.glob("*.onnx")):
            sess = ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])
            self.models.append((sess, sess.get_inputs()[0].name, crop_scale(f.name)))
        if not self.models:
            raise FileNotFoundError(f"no liveness models in {d}; see models/README.md (liveness is required)")

    def score(self, frame_bgr: np.ndarray, bbox_xyxy) -> float:
        """Probability that the face is real, 0-1 (mean over the models)."""
        probs = []
        for sess, name, scale in self.models:
            x = face_crop(frame_bgr, bbox_xyxy, scale).astype(np.float32).transpose(2, 0, 1)[None]
            out = sess.run(None, {name: x})[0][0].astype(np.float64)
            e = np.exp(out - out.max())
            probs.append(float(e[1] / e.sum()))
        return float(np.mean(probs))
