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
# Uses the InsightFace face detector (MIT-licensed code; its pretrained models are for non-commercial research
# only, see THIRD_PARTY_NOTICES.md). Any detector returning two eye centres can replace it.

"""Find the two eye centres in a photo and reject photos that are unsuitable for eye-based verification."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


class QualityError(ValueError):
    """The photo cannot be used. `reason` is a short machine-readable code."""

    def __init__(self, reason: str, detail: str = "", yaw: float | None = None, bbox=None):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.yaw = yaw      # signed head turn (see EyeObservation.yaw_signed) when a face was found
        self.bbox = bbox    # face box when a face was found


@dataclass(frozen=True)
class EyeObservation:
    left_eye: tuple[float, float]   # smaller x in the image
    right_eye: tuple[float, float]
    det_score: float
    eye_distance: float             # pixels
    yaw_ratio: float                # |nose offset from the eye midpoint| / eye distance (0 = frontal)
    bbox: tuple[float, float, float, float] | None = None   # face box x1, y1, x2, y2 (for liveness)
    coverage: float | None = None   # face box width / frame width
    # signed head turn: (nose x − eye-midpoint x) / eye distance in the un-mirrored camera image. Positive means the
    # person turned towards THEIR left (their nose moves towards the right of the camera image); 0 = frontal.
    yaw_signed: float = 0.0

    @property
    def eyes(self):
        return self.left_eye, self.right_eye


def check_quality(kps: np.ndarray, det_score: float, min_det_score: float = 0.5, min_eye_distance: float = 24.0,
                  max_yaw_ratio: float = 0.35) -> EyeObservation:
    """Quality rules on 5 detector key points (left eye, right eye, nose, mouth left, mouth right)."""
    kps = np.asarray(kps, np.float32).reshape(-1, 2)
    left, right = sorted([tuple(map(float, kps[0])), tuple(map(float, kps[1]))])
    eye_distance = float(np.hypot(right[0] - left[0], right[1] - left[1]))
    if det_score < min_det_score:
        raise QualityError("low_confidence", f"face detection score {det_score:.2f} < {min_det_score}")
    if eye_distance < min_eye_distance:
        raise QualityError("too_small", f"eyes {eye_distance:.0f}px apart, need >= {min_eye_distance:.0f}px")
    yaw_ratio, yaw_signed = 0.0, 0.0
    if len(kps) >= 3:
        mid_x = (left[0] + right[0]) / 2
        yaw_signed = (float(kps[2][0]) - mid_x) / eye_distance
        yaw_ratio = abs(yaw_signed)
        if yaw_ratio > max_yaw_ratio:
            raise QualityError("head_turned", f"face turned too far (ratio {yaw_ratio:.2f} > {max_yaw_ratio})",
                               yaw=yaw_signed)
    return EyeObservation(left, right, float(det_score), eye_distance, yaw_ratio, yaw_signed=yaw_signed)


class EyeLocator:
    """InsightFace detector wrapper: exactly one clear face, frontal enough, eyes large enough."""

    def __init__(self, det_size: int = 320, min_det_score: float = 0.5, min_eye_distance: float = 24.0,
                 max_yaw_ratio: float = 0.35, second_face_ratio: float = 0.3,
                 min_coverage: float = 0.10, max_coverage: float = 0.60):
        from eyeauth.detection import make_detector
        from eyeauth.inference import default_providers

        # Core ML when available: identical landmarks to the CPU at det 320, ~25% faster (20 vs 27 ms per frame)
        self.detector = make_detector(det_size, providers=default_providers())
        self.min_det_score, self.min_eye_distance = min_det_score, min_eye_distance
        self.max_yaw_ratio, self.second_face_ratio = max_yaw_ratio, second_face_ratio
        self.min_coverage, self.max_coverage = min_coverage, max_coverage

    def __call__(self, image_bgr: np.ndarray) -> EyeObservation:
        if image_bgr is None or getattr(image_bgr, "ndim", 0) != 3:
            raise QualityError("bad_image", "expected a colour image")
        faces = [f for f in self.detector.get(image_bgr) if f.kps is not None]
        if not faces:
            raise QualityError("no_face", "no face found")
        area = lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        faces.sort(key=area, reverse=True)
        if len(faces) > 1 and area(faces[1]) >= self.second_face_ratio * area(faces[0]):
            raise QualityError("multiple_faces", "more than one person in the photo")
        f = faces[0]
        coverage = float(f.bbox[2] - f.bbox[0]) / image_bgr.shape[1]
        if coverage < self.min_coverage:
            raise QualityError("too_far", f"face is {coverage:.0%} of the frame width")
        if coverage > self.max_coverage:
            raise QualityError("too_close", f"face is {coverage:.0%} of the frame width")
        bbox = tuple(float(v) for v in f.bbox[:4])
        try:
            obs = check_quality(f.kps, float(f.det_score), self.min_det_score, self.min_eye_distance, self.max_yaw_ratio)
        except QualityError as e:
            e.bbox = bbox
            raise
        return replace(obs, bbox=bbox, coverage=coverage)
