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

"""human-eyes-dataset helpers.

`labeled/` holds the same images as `original/`, darkened to about half brightness everywhere except
inside the eye rectangles (which keep the original pixels and get a magenta outline). No annotation files. `parse_boxes` recovers the rectangles; `--check` measures how often the detector's
eye key points (used to build the student's eye band) fall inside a drawn box.

Usage: python -m eyeauth.data.eyes_dataset --check [--limit 300]
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from eyeauth.paths import EYES_DATASET, REPORTS


def magenta_mask(labeled: np.ndarray) -> np.ndarray:
    """Pixels that are strongly magenta (high red and blue, low green)."""
    b, g, r = [labeled[..., i].astype(np.int16) for i in range(3)]
    return ((r > 150) & (b > 150) & (g < 110) & (r - g > 90) & (b - g > 90)).astype(np.uint8)


def undimmed_mask(original: np.ndarray, labeled: np.ndarray) -> np.ndarray:
    """Pixels whose brightness was kept (inside a box) rather than halved (outside)."""
    go = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gl = cv2.cvtColor(labeled, cv2.COLOR_BGR2GRAY).astype(np.float32)
    go, gl = cv2.blur(go, (3, 3)), cv2.blur(gl, (3, 3))
    ratio = gl / (go + 1.0)
    return ((ratio > 0.8) & (go > 30)).astype(np.uint8)


def parse_boxes(labeled: np.ndarray, original: np.ndarray | None = None, min_frac: float = 0.02) -> list[tuple[int, int, int, int]]:
    """Return eye rectangles as (x0, y0, x1, y1), largest first.

    With the original image the undimmed region is used (reliable); without it only the magenta outline.
    """
    mask = magenta_mask(labeled)
    if original is not None:
        mask |= undimmed_mask(original, labeled)
    k = max(3, int(round(min(labeled.shape[:2]) * 0.01)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    min_side = max(6, int(min(labeled.shape[:2]) * min_frac))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w >= min_side and h >= min_side:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return boxes


def inside(pt, box) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()
    from eyeauth.detection import make_detector, pick_face

    det = make_detector(320)
    names = sorted(p.name for p in (EYES_DATASET / "original").glob("*.jpg"))[: args.limit]
    n_img = n_boxes_ok = n_face = eyes_total = eyes_hit = 0
    box_counts = {}
    for name in names:
        orig = cv2.imread(str(EYES_DATASET / "original" / name))
        lab = cv2.imread(str(EYES_DATASET / "labeled" / name))
        if orig is None or lab is None or orig.shape != lab.shape:
            continue
        n_img += 1
        boxes = parse_boxes(lab, orig)
        box_counts[len(boxes)] = box_counts.get(len(boxes), 0) + 1
        if not boxes:
            continue
        n_boxes_ok += 1
        face = pick_face(det.get(orig), orig.shape)
        if face is None:
            continue
        n_face += 1
        for eye in face.kps[:2]:
            eyes_total += 1
            eyes_hit += any(inside(eye, b) for b in boxes)
    result = {
        "images_checked": n_img,
        "images_with_parsed_boxes": n_boxes_ok,
        "boxes_per_image_histogram": {str(k): v for k, v in sorted(box_counts.items())},
        "images_with_detected_face": n_face,
        "eye_keypoints_inside_a_drawn_box": f"{eyes_hit}/{eyes_total} = {eyes_hit / max(eyes_total, 1):.3f}",
    }
    print(json.dumps(result, indent=2))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "eye_box_check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
