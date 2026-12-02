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

"""Active anti-spoofing: head-turn challenge, frozen-frame (injection) detection and virtual-camera blocking.

These complement passive liveness (MiniFASNet, eyeauth/auth/liveness.py):

- Head-turn challenge. The server picks a random direction (or two) and the person turns their head that way and
  back. Progress is read from the signed head turn of every streamed frame, including frames rejected for being
  turned. A printed photo, a still on a screen or a pre-recorded clip cannot follow a random instruction.
- Frozen frames. A real camera adds sensor noise, so two consecutive frames are never byte-identical. A still image
  fed in as "video" produces identical face crops. Several in a row mark the capture as injected.
- Virtual cameras. Browsers expose the camera's label; known virtual-camera software is refused. The label is
  reported by the client, so this only stops casual misuse; it is not a security boundary on its own.
"""
from __future__ import annotations

import hashlib
import re
import secrets

import numpy as np

DIRECTIONS = ("left", "right")   # from the person's own point of view

VIRTUAL_CAMERA = re.compile(
    r"obs|virtual|manycam|snap camera|xsplit|camtwist|mmhmm|splitcam|youcam|e2esoft|chromacam|vcam|fake|dummy|"
    r"screen capture|loopback|webcamoid|cyberlink",
    re.I,
)


def is_virtual_camera(label: str | None) -> bool:
    return bool(label) and bool(VIRTUAL_CAMERA.search(label))


def frame_fingerprint(thumb: np.ndarray) -> str:
    """Exact fingerprint of a face thumbnail; equal fingerprints mean byte-identical face crops."""
    return hashlib.sha1(np.ascontiguousarray(thumb).tobytes()).hexdigest()[:16]


def longest_identical_run(fingerprints: list[str | None]) -> int:
    """Length of the longest run of consecutive identical fingerprints (frames without a face are skipped)."""
    best = run = 0
    prev = None
    for fp in fingerprints:
        if fp is None:
            continue
        run = run + 1 if fp == prev else 1
        prev = fp
        best = max(best, run)
    return best


def turned_towards(yaw: float, direction: str, turn: float) -> bool:
    """Positive signed yaw = the person turned towards their LEFT (see EyeObservation.yaw_signed)."""
    return yaw >= turn if direction == "left" else yaw <= -turn


def challenge_progress(yaws: list[float | None], directions: list[str], turn: float = 0.22,
                       frontal: float = 0.12) -> dict:
    """Walk the per-frame signed yaws (in arrival order) through the challenge.

    Each step needs a frame turned the requested way (|yaw| >= turn, right sign) followed by a frame back near
    frontal (|yaw| <= frontal). Returns how many steps are done, the current instruction and the index of the frame
    that completed the last step (frames after it are "post-challenge").
    """
    step, phase, done_at = 0, "turn", None
    for i, y in enumerate(yaws):
        if step >= len(directions) or y is None:
            continue
        if phase == "turn" and turned_towards(y, directions[step], turn):
            phase = "return"
        elif phase == "return" and abs(y) <= frontal:
            step, phase, done_at = step + 1, "turn", i
    complete = step >= len(directions)
    current = None if complete else directions[step]
    return {"steps_done": step, "steps": len(directions), "complete": complete, "direction": current,
            "phase": None if complete else phase, "completed_at": done_at}


def pick_directions(n: int) -> list[str]:
    """n random directions (cryptographic randomness); with two steps they always differ, so one recorded turn
    cannot pass."""
    first = DIRECTIONS[secrets.randbelow(2)]
    if n <= 1:
        return [first]
    return [first, "right" if first == "left" else "left"]
