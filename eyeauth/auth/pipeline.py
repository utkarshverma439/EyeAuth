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

"""EyeAuthPipeline: 1:1 eye-region authentication with face variants, liveness and step-up confirmation.

Frames.  Every request carries several webcam frames (3-8). Each frame must pass the photo-quality checks
(one clear, frontal face at a sensible distance); unusable frames are skipped. Passive liveness is decided over
the request: the mean liveness of the face frames must reach the level's threshold and at least min_live_ratio
of them must pass individually, otherwise the request is treated as a spoof (a failed attempt on login).

Register a new account   register(user, variant, frames)
  - the name must be new; >= enroll_frames_min usable live frames; all frames show the same person;
  - the eyes must not match any other account (duplicate check).
Add a variant (max 3)    add_variant(user, variant, frames, step_up_token)
  - needs a step-up token from a login within the last few minutes (proves the account owner is present);
  - the new variant must match one of the account's existing variants (cannot add someone else's face).
Face-only login (1:N)    identify(frames)
  - compares with every account; the threshold rises with the number of accounts (config.IDENTIFY_THRESHOLDS),
    the best account must beat the runner-up by identify_margin, and the account must not be locked;
  - refused above 100 accounts; repeated failures lock face-only login for everyone for a while.
Log in with user name    verify(user, frames)
  - all usable frames must show the same person; probe = mean of their eye vectors;
  - score = best cosine between the probe and each variant (variant = mean of its enrolment vectors);
  - match if score >= the level's threshold. A match returns a single-use step-up token.
Lockout                  max_failures failed logins (no match, spoof, mixed people) within failure_window_s
                         lock the account for lockout_s. Unusable photos do not count.
Delete                   delete_variant / delete_user need a step-up token (or operator=True for the local CLI).

Capture sessions (capture.py) add a head-turn challenge, frozen-frame detection and virtual-camera blocking.
NOT covered: 3D masks and skilled video replay; these layers reduce but do not eliminate presentation attacks.
Use as one factor together with others for sensitive data.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from eyeauth.auth.config import AuthConfig
from eyeauth.auth.locator import EyeLocator, QualityError
from eyeauth.auth.reasons import Reason, message
from eyeauth.auth.store import TemplateStore
from eyeauth.inference import EyeBand, read_key_file
from eyeauth.paths import CACHE

DEFAULT_DB = CACHE / "eyeauth.db"
DEFAULT_STORE_KEY = CACHE / "keys" / "store.key"
DEFAULT_MODEL_KEY = CACHE / "keys" / "model.key"
IDENTIFY_KEY = "\nface-id"   # attempts bucket for face-only login (cannot collide: user names forbid newlines)
# frame problems that count as a failed sign-in attempt (an attack is likely), unlike unusable photos
COUNTED_PROBLEMS = (Reason.LIVENESS_FAILED, Reason.INCONSISTENT_FRAMES, Reason.REPLAY_SUSPECTED,
                    Reason.CHALLENGE_FAILED)   # attempts bucket for face-only login (cannot collide: user names forbid NUL)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _centroid(vectors: np.ndarray) -> np.ndarray:
    return _unit(_unit(vectors).mean(0))


def face_thumb(img, bbox, size: int = 64) -> np.ndarray:
    """64x64 grey crop of the face box: real cameras add noise to every frame, so consecutive crops are never
    byte-identical; injected still images are (see antispoof.frame_fingerprint)."""
    import cv2

    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else img
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(grey, (size, size), interpolation=cv2.INTER_AREA)


def _store_key(path: str | Path | None) -> bytes:
    env = os.environ.get("EYEAUTH_STORE_KEY")
    if env:
        return bytes.fromhex(env.strip())
    p = Path(path or os.environ.get("EYEAUTH_STORE_KEY_FILE") or DEFAULT_STORE_KEY).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"no store key at {p}; create one with: python -m eyeauth.auth init")
    return bytes.fromhex(read_key_file(p))


class EyeAuthPipeline:
    def __init__(self, model=None, locator=None, liveness=None, store: TemplateStore | None = None,
                 config: AuthConfig | None = None, db_path: str | Path | None = None,
                 store_key_file: str | Path | None = None, threads: int = 1):
        self.config = config or AuthConfig(level=os.environ.get("EYEAUTH_LEVEL", "high"))
        if model is None:
            if (not os.environ.get("EYEAUTH_MODEL_KEY") and not os.environ.get("EYEAUTH_MODEL_KEY_FILE")
                    and DEFAULT_MODEL_KEY.exists()):
                os.environ["EYEAUTH_MODEL_KEY_FILE"] = str(DEFAULT_MODEL_KEY)
            model = EyeBand(threads=threads, expected_sha256=os.environ.get("EYEAUTH_MODEL_SHA256"))
        if liveness is None:
            from eyeauth.auth.liveness import LivenessChecker
            liveness = LivenessChecker()
        self.model, self.liveness = model, liveness
        self.locator = locator or EyeLocator()
        self.store = store or TemplateStore(db_path or os.environ.get("EYEAUTH_DB") or DEFAULT_DB,
                                            _store_key(store_key_file))

    def warmup(self) -> None:
        """Run every model once so the first real request is not slowed by lazy initialisation."""
        img = np.full((480, 640, 3), 128, np.uint8)
        try:
            self.locator(img)
        except QualityError:
            pass
        except Exception:
            return
        if hasattr(self.liveness, "score"):
            self.liveness.score(img, (220, 140, 420, 380))
        if hasattr(self.model, "embed"):
            self.model.embed(img, ((280.0, 220.0), (360.0, 220.0)))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.store.close()

    # --- results -----------------------------------------------------------------------------------
    @staticmethod
    def _result(ok: bool, reason: Reason, user_id: str, **extra) -> dict:
        return {"ok": ok, "reason": reason.value, "message": message(reason), "user_id": user_id, **extra}

    @staticmethod
    def _check_user_id(user_id: str) -> str:
        user_id = (user_id or "").strip()
        if not 1 <= len(user_id) <= 64 or any(c in user_id for c in "\x00\n\r\t"):
            raise ValueError("user name must be 1-64 printable characters")
        return user_id

    def _check_variant(self, name: str) -> str:
        name = (name or "").strip()
        if not 1 <= len(name) <= 32 or any(c in name for c in "\x00\n\r\t"):
            raise ValueError("variant name must be 1-32 printable characters")
        return name

    # --- frames ------------------------------------------------------------------------------------
    def analyse_frame(self, img) -> dict:
        """One frame: quality, liveness and (if it could be used) the eye vector. Nothing is stored.

        Also returns, for anti-spoofing, the signed head turn (`yaw`, used by the head-turn challenge) and a tiny
        grey thumbnail of the face (`thumb`, used to detect frozen/injected still frames)."""
        try:
            obs = self.locator(img)
        except QualityError as e:
            rec = {"face": False, "reason": e.reason}
            if getattr(e, "yaw", None) is not None:
                rec["yaw"] = float(e.yaw)
            if getattr(e, "bbox", None) is not None:
                rec["thumb"] = face_thumb(img, e.bbox)
            return rec
        live = float(self.liveness.score(img, obs.bbox)) if obs.bbox is not None else 0.0
        rec = {"face": True, "live": live, "reason": "good" if live >= self.config.liveness_threshold else "liveness_low",
               "yaw": float(getattr(obs, "yaw_signed", 0.0))}
        if obs.bbox is not None:
            rec["thumb"] = face_thumb(img, obs.bbox)
        if live >= self.config.liveness_threshold:
            rec["vector"] = self.model.embed(img, obs.eyes)
        return rec

    def combine(self, records: list, received: int | None = None) -> dict:
        """Request-level decision over analysed frames (see analyse)."""
        cfg = self.config
        faces = [r for r in records if r["face"]]
        rejects = {}
        for r in records:
            if not r["face"]:
                rejects[r["reason"]] = rejects.get(r["reason"], 0) + 1
        scores = [r["live"] for r in faces]
        spoof = bool(faces) and (float(np.mean(scores)) < cfg.liveness_threshold or
                                 sum(s_ >= cfg.liveness_threshold for s_ in scores) < cfg.min_live_ratio * len(faces))
        vectors = [] if spoof else [r["vector"] for r in faces if "vector" in r]
        main_reject = max(rejects, key=rejects.get) if rejects else None
        return {"vectors": np.array(vectors, np.float32).reshape(-1, 512),
                "received": len(records) if received is None else received,
                "usable": len(vectors), "spoof": spoof,
                "liveness_min": min(scores) if scores else None,
                "liveness_mean": float(np.mean(scores)) if scores else None,
                "rejects": rejects, "main_reject": main_reject}

    def analyse(self, frames) -> dict:
        """Quality + liveness + embedding for each frame.

        Liveness is decided over the request, not per frame (single frames are noisy, e.g. with a mask):
        the request is a spoof if the mean liveness of the face frames is below the threshold, or fewer than
        min_live_ratio of them pass individually. Only frames that pass are embedded.
        """
        frames = list(frames)
        if not 1 <= len(frames) <= 8:
            raise ValueError("send 1-8 frames")
        return self.combine([self.analyse_frame(img) for img in frames])

    def _frames_consistent(self, v: np.ndarray) -> tuple[bool, float]:
        if len(v) < 2:
            return True, 1.0
        u = _unit(v)
        sims = u @ u.T
        worst = float(sims[np.triu_indices(len(u), 1)].min())
        return worst >= self.config.frame_consistency, worst

    def _frame_problem(self, a: dict, need: int) -> Reason | None:
        if a["spoof"]:
            return Reason(a.get("spoof_reason") or Reason.LIVENESS_FAILED.value)
        if a["usable"] < need:
            return Reason(a["main_reject"]) if a["main_reject"] else Reason.NOT_ENOUGH_FRAMES
        ok, _ = self._frames_consistent(a["vectors"])
        return None if ok else Reason.INCONSISTENT_FRAMES

    def _matches_other_user(self, user_id: str, centroid: np.ndarray) -> bool:
        for uid, _, vec in self.store.all_variants():
            if uid != user_id and float(_centroid(vec) @ centroid) >= self.config.duplicate_threshold:
                return True
        return False

    # --- enrolment ---------------------------------------------------------------------------------
    def register(self, user_id: str, variant: str, frames, analysis: dict | None = None) -> dict:
        user_id, variant = self._check_user_id(user_id), self._check_variant(variant)
        if self.store.user_exists(user_id):
            return self._done(user_id, "register", self._result(False, Reason.ALREADY_ENROLLED, user_id))
        return self._enrol(user_id, variant, frames, action="register", link=False, analysis=analysis)

    def add_variant(self, user_id: str, variant: str, frames, step_up_token: str | None = None,
                    operator: bool = False, analysis: dict | None = None) -> dict:
        user_id, variant = self._check_user_id(user_id), self._check_variant(variant)
        cfg = self.config
        if not self.store.user_exists(user_id):
            return self._done(user_id, "add_variant", self._result(False, Reason.NOT_ENROLLED, user_id))
        names = self.store.variant_names(user_id)
        if len(names) >= cfg.max_variants:
            return self._done(user_id, "add_variant", self._result(False, Reason.VARIANT_LIMIT, user_id))
        if variant in names:
            return self._done(user_id, "add_variant", self._result(False, Reason.VARIANT_EXISTS, user_id))
        if not operator and not self.store.consume_step_up(user_id, step_up_token):
            return self._done(user_id, "add_variant", self._result(False, Reason.STEP_UP_REQUIRED, user_id))
        return self._enrol(user_id, variant, frames, action="add_variant", link=True, analysis=analysis)

    def _enrol(self, user_id: str, variant: str, frames, action: str, link: bool, analysis: dict | None = None) -> dict:
        a = analysis if analysis is not None else self.analyse(frames)
        frames_info = {"received": a["received"], "usable": a["usable"]}
        problem = self._frame_problem(a, self.config.enroll_frames_min)
        if problem:
            return self._done(user_id, action, self._result(False, problem, user_id, frames=frames_info))
        centroid = _centroid(a["vectors"])
        existing = self.store.get_variants(user_id) if link else {}
        if existing:  # a further variant must be the same person as the account's existing ones
            best = max(float(_centroid(v) @ centroid) for v in existing.values())
            if best < self.config.link_threshold:
                return self._done(user_id, action, self._result(False, Reason.NOT_SAME_PERSON, user_id,
                                                                frames=frames_info), score=best)
        if self._matches_other_user(user_id, centroid):
            return self._done(user_id, action, self._result(False, Reason.DUPLICATE, user_id, frames=frames_info))
        self.store.add_variant(user_id, variant, a["vectors"])
        reason = Reason.VARIANT_ADDED if link else Reason.REGISTERED
        return self._done(user_id, action, self._result(True, reason, user_id, variant=variant,
                                                        variants=self.store.variant_names(user_id),
                                                        frames=frames_info))

    # --- login -------------------------------------------------------------------------------------
    def _locked(self, user_id: str) -> bool:
        cfg = self.config
        n, last = self.store.failures_since(user_id, time.time() - cfg.failure_window_s - cfg.lockout_s)
        return n >= cfg.max_failures and last is not None and time.time() < last + cfg.lockout_s

    def verify(self, user_id: str, frames) -> dict:
        user_id = self._check_user_id(user_id)
        cfg = self.config
        base = {"threshold": cfg.threshold, "level": cfg.level}
        if self._locked(user_id):
            return self._done(user_id, "verify", self._result(False, Reason.LOCKED_OUT, user_id, **base))
        variants = self.store.get_variants(user_id)
        if not variants:
            return self._done(user_id, "verify", self._result(False, Reason.NOT_ENROLLED, user_id, **base))
        a = self.analyse(frames)
        info = {**base, "frames": {"received": a["received"], "usable": a["usable"]},
                "liveness": None if a["liveness_mean"] is None else round(a["liveness_mean"], 3)}
        problem = self._frame_problem(a, cfg.verify_frames_min)
        if problem:
            counts = problem in COUNTED_PROBLEMS
            if counts:
                self.store.record_failure(user_id)
            return self._done(user_id, "verify", self._result(False, problem, user_id, **info,
                                                              **self._attempts_left(user_id, counts)))
        probe = _centroid(a["vectors"])
        scores = {name: float(_centroid(v) @ probe) for name, v in variants.items()}
        best = max(scores, key=scores.get)
        score = scores[best]
        if score >= cfg.threshold:
            self.store.clear_failures(user_id)
            token = self.store.issue_step_up(user_id, cfg.step_up_ttl_s)
            return self._done(user_id, "verify", self._result(True, Reason.MATCH, user_id, score=round(score, 4),
                                                             variant=best, step_up_token=token, **info), score=score)
        self.store.record_failure(user_id)
        return self._done(user_id, "verify", self._result(False, Reason.NO_MATCH, user_id, score=round(score, 4),
                                                          **info, **self._attempts_left(user_id, True)), score=score)

    def _identify_locked(self) -> bool:
        cfg = self.config
        n, last = self.store.failures_since(IDENTIFY_KEY, time.time() - cfg.identify_window_s - cfg.identify_lockout_s)
        return n >= cfg.identify_max_failures and last is not None and time.time() < last + cfg.identify_lockout_s

    def identify(self, frames, analysis: dict | None = None) -> dict:
        """Face-only login: find which account these frames belong to (1:N), with strict safeguards."""
        cfg = self.config
        audit_user = "(face-only)"
        users = self.store.users()
        thr = cfg.identify_threshold(len(users))
        base = {"threshold": thr, "level": cfg.level, "accounts": len(users)}
        if not users:
            return self._done(audit_user, "identify", self._result(False, Reason.NO_ACCOUNTS, None, **base))
        if thr is None or self._identify_locked():
            return self._done(audit_user, "identify", self._result(False, Reason.IDENTIFY_UNAVAILABLE, None, **base))
        a = analysis if analysis is not None else self.analyse(frames)
        info = {**base, "frames": {"received": a["received"], "usable": a["usable"]},
                "liveness": None if a["liveness_mean"] is None else round(a["liveness_mean"], 3)}
        problem = self._frame_problem(a, cfg.verify_frames_min)
        if problem:
            if problem in COUNTED_PROBLEMS:
                self.store.record_failure(IDENTIFY_KEY)
            return self._done(audit_user, "identify", self._result(False, problem, None, **info))
        probe = _centroid(a["vectors"])
        per_user = {}
        for uid, name, vec in self.store.all_variants():
            s_ = float(_centroid(vec) @ probe)
            if s_ > per_user.get(uid, (-2.0, None))[0]:
                per_user[uid] = (s_, name)
        ranked = sorted(per_user.items(), key=lambda kv: kv[1][0], reverse=True)
        best_user, (best, variant) = ranked[0]
        second = ranked[1][1][0] if len(ranked) > 1 else -1.0
        margin = best - second
        if best < thr:
            self.store.record_failure(IDENTIFY_KEY)
            return self._done(audit_user, "identify", self._result(False, Reason.NOT_RECOGNISED, None, **info),
                              score=best)
        if margin < cfg.identify_margin:
            self.store.record_failure(IDENTIFY_KEY)
            return self._done(audit_user, "identify", self._result(False, Reason.AMBIGUOUS, None, **info), score=best)
        if self._locked(best_user):
            return self._done(best_user, "identify", self._result(False, Reason.LOCKED_OUT, None, **info))
        self.store.clear_failures(best_user)
        token = self.store.issue_step_up(best_user, cfg.step_up_ttl_s)
        return self._done(best_user, "identify", self._result(True, Reason.MATCH, best_user, score=round(best, 4),
                                                             margin=round(margin, 4), variant=variant,
                                                             step_up_token=token, **info), score=best)

    def _attempts_left(self, user_id: str, counted: bool) -> dict:
        if not counted:
            return {}
        n, _ = self.store.failures_since(user_id, time.time() - self.config.failure_window_s)
        return {"attempts_left": max(0, self.config.max_failures - n)}

    # --- management --------------------------------------------------------------------------------
    def account(self, user_id: str) -> dict:
        user_id = self._check_user_id(user_id)
        return {"user_id": user_id, "exists": self.store.user_exists(user_id),
                "variants": self.store.variant_names(user_id), "max_variants": self.config.max_variants,
                "locked": self._locked(user_id)}

    def delete_variant(self, user_id: str, variant: str, step_up_token: str | None = None,
                       operator: bool = False) -> dict:
        user_id, variant = self._check_user_id(user_id), self._check_variant(variant)
        names = self.store.variant_names(user_id)
        if variant not in names:
            return self._done(user_id, "delete_variant", self._result(False, Reason.VARIANT_NOT_FOUND, user_id))
        if not operator and not self.store.consume_step_up(user_id, step_up_token):
            return self._done(user_id, "delete_variant", self._result(False, Reason.STEP_UP_REQUIRED, user_id))
        if len(names) == 1:  # last variant: delete the whole account
            self.store.delete_user(user_id)
        else:
            self.store.delete_variant(user_id, variant)
        return self._done(user_id, "delete_variant", self._result(True, Reason.DELETED, user_id,
                                                                  variants=self.store.variant_names(user_id)))

    def delete_user(self, user_id: str, step_up_token: str | None = None, operator: bool = False) -> dict:
        user_id = self._check_user_id(user_id)
        if not self.store.user_exists(user_id):
            return self._done(user_id, "delete_user", self._result(False, Reason.NOT_ENROLLED, user_id))
        if not operator and not self.store.consume_step_up(user_id, step_up_token):
            return self._done(user_id, "delete_user", self._result(False, Reason.STEP_UP_REQUIRED, user_id))
        self.store.delete_user(user_id)
        return self._done(user_id, "delete_user", self._result(True, Reason.DELETED, user_id))

    def users(self) -> list[str]:
        return self.store.users()

    def identify_status(self) -> dict:
        n = len(self.store.users())
        thr = self.config.identify_threshold(n)
        return {"accounts": n, "available": thr is not None and n > 0 and not self._identify_locked(),
                "threshold": thr, "locked": self._identify_locked()}

    def _done(self, user_id: str, action: str, result: dict, score: float | None = None) -> dict:
        self.store.audit(user_id, action, "ok" if result["ok"] else "rejected", result["reason"],
                         None if score is None else round(score, 4))
        return result
