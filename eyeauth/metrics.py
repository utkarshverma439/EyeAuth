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

"""Verification metrics from genuine (same person) and impostor (different people) cosine scores."""
from __future__ import annotations

import numpy as np


def _rates(gen: np.ndarray, imp: np.ndarray, thr: float) -> tuple[float, float]:
    """(FAR, FRR) when 'same person' means score >= thr."""
    return float((imp >= thr).mean()), float((gen < thr).mean())


def eer(gen: np.ndarray, imp: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold where FAR and FRR cross."""
    thr = np.unique(np.concatenate([gen, imp]))
    gs, is_ = np.sort(gen), np.sort(imp)
    frr = np.searchsorted(gs, thr, side="left") / len(gs)
    far = 1.0 - np.searchsorted(is_, thr, side="left") / len(is_)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


def best_accuracy_threshold(gen: np.ndarray, imp: np.ndarray) -> tuple[float, float]:
    """Threshold maximising balanced accuracy (mean of TAR and TRR). Returns (accuracy, threshold)."""
    thr = np.unique(np.concatenate([gen, imp]))
    gs, is_ = np.sort(gen), np.sort(imp)
    frr = np.searchsorted(gs, thr, side="left") / len(gs)
    far = 1.0 - np.searchsorted(is_, thr, side="left") / len(is_)
    acc = 1.0 - (far + frr) / 2
    i = int(np.argmax(acc))
    return float(acc[i]), float(thr[i])


def at_threshold(gen: np.ndarray, imp: np.ndarray, thr: float) -> dict:
    far, frr = _rates(gen, imp, thr)
    return {"threshold": thr, "accuracy": 1.0 - (far + frr) / 2, "far": far, "frr": frr}


def tar_at_far(gen: np.ndarray, imp: np.ndarray, far_target: float) -> float:
    """True accept rate at the lowest threshold whose FAR is <= far_target."""
    is_ = np.sort(imp)
    k = int(np.floor(far_target * len(is_)))  # impostors allowed above threshold
    thr = is_[len(is_) - k - 1] if k < len(is_) else -np.inf
    return float((gen > thr).mean())


def threshold_at_far(imp: np.ndarray, far_target: float) -> float:
    """Smallest threshold whose FAR on these impostor scores is <= far_target (accept = score >= threshold)."""
    is_ = np.sort(imp)
    k = int(np.floor(far_target * len(is_)))
    return float(np.nextafter(is_[len(is_) - k - 1], np.inf)) if k < len(is_) else float(is_[0])


def summary(gen: np.ndarray, imp: np.ndarray, thr: float | None = None) -> dict:
    e, e_thr = eer(gen, imp)
    acc, acc_thr = best_accuracy_threshold(gen, imp)
    out = {"n_genuine": int(len(gen)), "n_impostor": int(len(imp)), "eer": e, "eer_threshold": e_thr,
           "best_accuracy_on_this_set": acc, "best_accuracy_threshold": acc_thr,
           "tar_at_far_1e-2": tar_at_far(gen, imp, 1e-2), "tar_at_far_1e-3": tar_at_far(gen, imp, 1e-3)}
    if thr is not None:
        out["at_fixed_threshold"] = at_threshold(gen, imp, thr)
    return out
