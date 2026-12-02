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

import numpy as np

from eyeauth import metrics
from eyeauth.data.augment import student_view, to_tensor_input
from eyeauth.data.datasets import celeba_splits
from eyeauth.data.eyes_dataset import parse_boxes
from eyeauth.geometry import (
    ARCFACE_DST,
    BAND_BOTTOM,
    BAND_TOP,
    FILL_VALUE,
    LOOSE_OFFSET,
    eye_band_from_eyes,
    face_from_loose,
    loose_align,
    similarity_from_points,
)


def test_similarity_recovers_known_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 100, (5, 2))
    a, s, t = 0.3, 1.7, np.array([5.0, -3.0])
    r = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = src @ r.T + t
    m = similarity_from_points(src, dst)
    assert np.allclose(m[:, :2], r, atol=1e-4) and np.allclose(m[:, 2], t, atol=1e-3)


def test_two_point_similarity_maps_eyes_exactly():
    m = similarity_from_points(np.array([[10.0, 20.0], [50.0, 25.0]]), ARCFACE_DST[:2])
    mapped = np.array([[10.0, 20.0, 1.0], [50.0, 25.0, 1.0]]) @ m.T
    assert np.allclose(mapped, ARCFACE_DST[:2], atol=1e-3)


def test_loose_align_puts_face_in_template():
    img = np.zeros((300, 300, 3), np.uint8)
    kps = ARCFACE_DST * 2 + 20
    crop, k = loose_align(img, kps)
    assert crop.shape == (160, 160, 3)
    assert np.allclose(k, ARCFACE_DST + LOOSE_OFFSET, atol=1e-2)
    assert face_from_loose(crop).shape == (112, 112, 3)


def test_eye_band_masks_outside_rows():
    img = np.full((200, 200, 3), 50, np.uint8)
    band = eye_band_from_eyes(img, (60, 80), (130, 80))
    assert band.shape == (112, 112, 3)
    assert (band[:BAND_TOP] == FILL_VALUE).all() and (band[BAND_BOTTOM:] == FILL_VALUE).all()
    assert (band[BAND_TOP:BAND_BOTTOM] == 50).all()


def test_template_is_roughly_symmetric_for_flip_averaging():
    centre = (ARCFACE_DST[0, 0] + ARCFACE_DST[1, 0]) / 2
    assert abs(centre - 55.5) < 0.5  # flipping the 112 crop swaps the eyes within ~1 px


def test_student_view_train_and_eval_shapes():
    rng = np.random.default_rng(0)
    loose = rng.integers(0, 255, (160, 160, 3), dtype=np.uint8)
    kps = (ARCFACE_DST + LOOSE_OFFSET).astype(np.float32)
    for train in (False, True):
        v = student_view(loose, kps, rng, train)
        assert v.shape == (112, 112, 3) and v.dtype == np.uint8
    x = to_tensor_input(v)
    assert x.shape == (3, 112, 112) and x.min() >= -1 and x.max() <= 1


def test_metrics_on_separable_and_overlapping_scores():
    gen, imp = np.array([0.8, 0.9, 0.7]), np.array([0.1, 0.2, 0.3])
    assert metrics.eer(gen, imp)[0] == 0
    assert metrics.best_accuracy_threshold(gen, imp)[0] == 1
    rng = np.random.default_rng(0)
    gen, imp = rng.normal(1, 1, 20000), rng.normal(-1, 1, 20000)
    e, thr = metrics.eer(gen, imp)
    assert abs(e - 0.1587) < 0.01 and abs(thr) < 0.05  # Phi(-1)
    r = metrics.at_threshold(gen, imp, 0.0)
    assert abs(r["far"] - 0.1587) < 0.01 and abs(r["frr"] - 0.1587) < 0.01
    assert metrics.tar_at_far(gen, imp, 0.5) > 0.95


def test_celeba_splits_are_person_disjoint():
    rows = [{"identity": i, "split": s} for i, s in
            [("a", "train"), ("a", "test"), ("b", "valid"), ("b", "train"), ("c", "train"), ("d", "valid"), ("d", "test")]]
    sp = celeba_splits(rows)
    ids = {k: {r["identity"] for r in v} for k, v in sp.items()}
    assert ids == {"train": {"c"}, "valid": {"b"}, "test": {"a", "d"}}


def test_parse_boxes_from_dimmed_labeled_image():
    rng = np.random.default_rng(0)
    orig = rng.integers(80, 200, (200, 200, 3), dtype=np.uint8)
    lab = (orig // 2).astype(np.uint8)
    for x0, y0, x1, y1 in [(30, 60, 80, 90), (110, 60, 160, 90)]:
        lab[y0:y1, x0:x1] = orig[y0:y1, x0:x1]
        lab[y0, x0:x1] = lab[y1 - 1, x0:x1] = (255, 0, 255)
        lab[y0:y1, x0] = lab[y0:y1, x1 - 1] = (255, 0, 255)
    boxes = parse_boxes(lab, orig)
    assert len(boxes) == 2
    for b in boxes:
        assert abs((b[2] - b[0]) - 50) <= 3 and abs((b[3] - b[1]) - 30) <= 3


def test_threshold_at_far_bounds_false_accepts():
    imp = np.random.default_rng(3).normal(size=50000)
    t = metrics.threshold_at_far(imp, 1e-3)
    assert (imp >= t).mean() <= 1e-3
