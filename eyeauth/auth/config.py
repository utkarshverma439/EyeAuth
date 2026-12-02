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

"""Authentication policy: security levels and limits.

Thresholds are cosine similarities for the shipped decision rule (best of the user's variants, each variant the
mean of its enrolment frames, probe = mean of the login frames). They were calibrated on person-disjoint CelebA
identities with scripts/calibrate_policy.py for the v0.1 model, using the worst case of 1 effective login frame
and 3 variants (results: docs/results/policy_calibration.json). A different model needs re-calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# level -> (match threshold, liveness threshold). Thresholds were chosen for false-accept targets of 1e-3 / 1e-4 / 1e-5
# per attempt on validation identities (scripts/calibrate_policy.py).
# Measured on 773 unseen CelebA test identities (596,756 impostor trials), worst case 3 variants / 1 frame:
#   standard 0.3522: FAR 0.106%,  FRR 3.6%
#   high     0.4366: FAR 0.009%,  FRR 5.0%
#   maximum  0.5085: FAR 0.0005%, FRR 8.3%   (only 3 false accepts observed: the estimate is imprecise)
SECURITY_LEVELS = {
    "standard": (0.3522, 0.50),
    "high": (0.4366, 0.60),
    "maximum": (0.5085, 0.70),
}
DEFAULT_LEVEL = "high"

# Face-only login (1:N): every enrolled account is a chance for a wrong match, so the threshold rises with the
# number of accounts. Calibrated with scripts/calibrate_identification.py (stranger accepted <= ~1e-4 per attempt on
# validation; test results in docs/results/identification_calibration.json):
#   <= 10 accounts: 0.52 (test: stranger 0.002%, wrong account 0.0006%)
#   <= 50 accounts: 0.60 (test: stranger 0.006%, wrong account 0.006%)
#   <=100 accounts: 0.63 (test: stranger 0.015%, wrong account 0.015%)
# Above 100 accounts face-only login is refused: use the user-name (1:1) login.
IDENTIFY_THRESHOLDS = ((10, 0.52), (50, 0.60), (100, 0.63))


@dataclass
class AuthConfig:
    level: str = DEFAULT_LEVEL
    threshold: float | None = None            # None -> from the level
    liveness_threshold: float | None = None   # None -> from the level; probability a frame is a real face
    # enrolment
    max_variants: int = 3
    enroll_frames_min: int = 3                # usable frames needed to register a variant
    link_threshold: float | None = None       # a new variant must match an existing one (None -> "standard")
    duplicate_threshold: float | None = None  # must not match another user (None -> "standard")
    step_up_ttl_s: float = 300                # how long a successful login allows variant changes
    # login
    verify_frames_min: int = 3                # usable, live frames needed
    min_live_ratio: float = 0.6               # share of face frames that must individually pass liveness; the
                                              # mean liveness over those frames must also reach the threshold
    frame_consistency: float | None = None    # all login frames must match each other (None -> "standard")
    # active anti-spoofing (eyeauth/auth/antispoof.py)
    active_liveness: str = "adaptive"         # "off" | "adaptive" | "always": when to ask for a head-turn challenge.
                                              # adaptive = at every registration, at the "maximum" level, and when
                                              # passive liveness is borderline (mean < threshold + challenge_margin)
    challenge_margin: float = 0.20
    challenge_turn: float = 0.22              # |signed yaw| that counts as "turned" (nose offset / eye distance)
    challenge_frontal: float = 0.12           # |signed yaw| that counts as "back to frontal"
    challenge_frames_after: int = 2           # good frontal frames needed after the last turn before deciding
    frozen_max: int = 3                       # byte-identical consecutive face crops that mark a capture as injected
    block_virtual_cameras: bool = True        # refuse cameras whose browser label names known virtual-camera software
    # face-only login (1:N)
    identify_margin: float = 0.05             # best account must beat the second best by this much
    identify_max_failures: int = 10           # failed face-only logins (any account) before face-only login locks
    identify_window_s: float = 15 * 60
    identify_lockout_s: float = 15 * 60
    # lockout
    max_failures: int = 5
    failure_window_s: float = 15 * 60
    lockout_s: float = 30 * 60
    variant_names: tuple[str, ...] = field(default=("Natural", "Glasses", "Mask / covered", "Low light", "Other"))

    def identify_threshold(self, n_accounts: int) -> float | None:
        """Threshold for face-only login with n enrolled accounts, or None if face-only login is not allowed.
        Never lower than the level's 1:1 threshold."""
        for limit, thr in IDENTIFY_THRESHOLDS:
            if n_accounts <= limit:
                return max(thr, self.threshold)
        return None

    def __post_init__(self):
        if self.active_liveness not in ("off", "adaptive", "always"):
            raise ValueError("active_liveness must be off, adaptive or always")
        if self.level not in SECURITY_LEVELS:
            raise ValueError(f"level must be one of {sorted(SECURITY_LEVELS)}")
        thr, live = SECURITY_LEVELS[self.level]
        std = SECURITY_LEVELS["standard"][0]
        self.threshold = self.threshold if self.threshold is not None else thr
        self.liveness_threshold = self.liveness_threshold if self.liveness_threshold is not None else live
        self.link_threshold = self.link_threshold if self.link_threshold is not None else std
        self.duplicate_threshold = self.duplicate_threshold if self.duplicate_threshold is not None else std
        self.frame_consistency = self.frame_consistency if self.frame_consistency is not None else std
