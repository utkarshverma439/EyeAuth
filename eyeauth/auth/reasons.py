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

"""Machine-readable reason codes and the user-facing message for each (one source for API, CLI and UI).

Messages never include exception text, scores of other users or internal details.
"""
from enum import Enum


class Reason(str, Enum):
    # success
    MATCH = "match"
    REGISTERED = "registered"
    VARIANT_ADDED = "variant_added"
    DELETED = "deleted"
    # decisions
    NO_MATCH = "no_match"
    NOT_ENROLLED = "not_enrolled"
    NOT_RECOGNISED = "not_recognised"
    AMBIGUOUS = "ambiguous"
    IDENTIFY_UNAVAILABLE = "identify_unavailable"
    NO_ACCOUNTS = "no_accounts"
    LOCKED_OUT = "locked_out"
    LIVENESS_FAILED = "liveness_failed"
    REPLAY_SUSPECTED = "replay_suspected"
    VIRTUAL_CAMERA = "virtual_camera"
    CHALLENGE_FAILED = "challenge_failed"
    INCONSISTENT_FRAMES = "inconsistent_frames"
    NOT_ENOUGH_FRAMES = "not_enough_frames"
    # enrolment
    ALREADY_ENROLLED = "already_enrolled"
    VARIANT_LIMIT = "variant_limit"
    VARIANT_EXISTS = "variant_exists"
    VARIANT_NOT_FOUND = "variant_not_found"
    STEP_UP_REQUIRED = "step_up_required"
    NOT_SAME_PERSON = "not_same_person"
    DUPLICATE = "duplicate"
    # photo quality (per frame)
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    LOW_CONFIDENCE = "low_confidence"
    TOO_SMALL = "too_small"
    TOO_FAR = "too_far"
    TOO_CLOSE = "too_close"
    HEAD_TURNED = "head_turned"
    BAD_IMAGE = "bad_image"
    BAD_REQUEST = "bad_request"


MESSAGES = {
    Reason.MATCH: "Verified. Your eyes match.",
    Reason.REGISTERED: "Registered. You can now log in with your eyes.",
    Reason.VARIANT_ADDED: "Face variant added.",
    Reason.DELETED: "Deleted.",
    Reason.NO_MATCH: "Eyes do not match this account.",
    Reason.NOT_ENROLLED: "No account with that name. Register first.",
    Reason.NOT_RECOGNISED: "Not recognised. If you have an account, try again in better light or log in with your user name.",
    Reason.AMBIGUOUS: "Could not tell two accounts apart. Log in with your user name.",
    Reason.IDENTIFY_UNAVAILABLE: "Face-only login is not available right now. Log in with your user name.",
    Reason.NO_ACCOUNTS: "No accounts are registered yet. Register first.",
    Reason.LOCKED_OUT: "Too many failed attempts. This account is locked for a while.",
    Reason.LIVENESS_FAILED: "Liveness check failed. Use your real face, not a photo or screen.",
    Reason.REPLAY_SUSPECTED: "The camera feed looks frozen or injected. Use your device's real camera.",
    Reason.VIRTUAL_CAMERA: "Virtual cameras are not allowed. Choose your device's real camera.",
    Reason.CHALLENGE_FAILED: "The head-turn check was not completed. Try again and follow the arrow.",
    Reason.INCONSISTENT_FRAMES: "The camera saw more than one person during capture. Stay alone in view and try again.",
    Reason.NOT_ENOUGH_FRAMES: "Not enough clear frames. Face the camera in good light and hold still.",
    Reason.ALREADY_ENROLLED: "That user name is taken. If it is yours, log in and add a face variant.",
    Reason.VARIANT_LIMIT: "This account already has the maximum number of face variants.",
    Reason.VARIANT_EXISTS: "This account already has a variant with that name.",
    Reason.VARIANT_NOT_FOUND: "No such face variant.",
    Reason.STEP_UP_REQUIRED: "Log in again to confirm it is you before changing face variants.",
    Reason.NOT_SAME_PERSON: "The new variant does not match this account's eyes.",
    Reason.DUPLICATE: "Your eyes are already registered to another account. Log in to that account instead.",
    Reason.NO_FACE: "No face found. Face the camera in good light.",
    Reason.MULTIPLE_FACES: "More than one person in view.",
    Reason.LOW_CONFIDENCE: "Face not clear enough. Improve the light and face the camera.",
    Reason.TOO_SMALL: "Your eyes are too small in the picture. Move closer.",
    Reason.TOO_FAR: "Move closer to the camera.",
    Reason.TOO_CLOSE: "Move back a little from the camera.",
    Reason.HEAD_TURNED: "Look straight at the camera.",
    Reason.BAD_IMAGE: "The camera image could not be read.",
    Reason.BAD_REQUEST: "Invalid request.",
}


def message(reason) -> str:
    try:
        return MESSAGES[Reason(reason)]
    except ValueError:
        return "Request could not be completed."
