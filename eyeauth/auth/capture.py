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

"""Streaming capture sessions: the fast path for Face ID sign-in and face registration.

The client streams frames one by one. Each frame is analysed exactly once (quality, liveness, eye vector, head turn,
fingerprint) and the result is kept for this capture only. As soon as the most recent frames are good enough, the
decision is made inside that same request: no frame is uploaded or analysed twice.

Passive liveness is judged over a sliding window of the most recent face frames: at least `need` of them must pass,
the share of passing frames must be >= min_live_ratio and the mean liveness must reach the threshold.

Active anti-spoofing (eyeauth/auth/antispoof.py), decided per capture:
- frozen frames: `frozen_max` byte-identical face crops in a row end the capture as `replay_suspected`;
- head-turn challenge: issued when the passive check is ready and the policy asks for it (config.active_liveness);
  the decision then waits until every turn is done and `challenge_frames_after` good frontal frames follow.

Capture state lives in a CaptureStore: in memory for a single process, or in Redis (encrypted) so that several
server processes can share captures. Captures expire, have a frame limit and are single use. Registration captures
are bound to the signed-in user who started them. Nothing is written to disk.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import threading
import time

import numpy as np

from eyeauth.auth.antispoof import (
    challenge_progress,
    frame_fingerprint,
    is_virtual_camera,
    longest_identical_run,
    pick_directions,
)
from eyeauth.auth.reasons import Reason, message

HINTS = {
    "good": "Hold still…", "liveness_low": "Hold still, real face only",
    "no_face": "Center your face in the circle", "multiple_faces": "Only you in view, please",
    "low_confidence": "More light on your face", "too_far": "Move a little closer", "too_close": "Move back a little",
    "too_small": "Move a little closer", "head_turned": "Look straight at the camera", "bad_image": "Camera image not readable",
}


# ---------------------------------------------------------------------------------------------------------------
# state stores
# ---------------------------------------------------------------------------------------------------------------
class MemoryCaptureStore:
    """Capture state in this process (single server process / local use)."""

    def __init__(self, max_sessions: int = 64):
        self.max_sessions = max_sessions
        self._caps: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create(self, cid: str, meta: dict, ttl_s: float) -> None:
        now = time.time()
        with self._lock:
            for k in [k for k, c in self._caps.items() if c["expires"] < now]:
                del self._caps[k]
            if len(self._caps) >= self.max_sessions:
                del self._caps[min(self._caps, key=lambda k: self._caps[k]["expires"])]
            self._caps[cid] = {"meta": dict(meta), "records": [], "expires": now + ttl_s, "claimed": False, "extra": {}}

    def get(self, cid: str) -> dict | None:
        with self._lock:
            c = self._caps.get(cid)
            if not c or c["expires"] < time.time():
                self._caps.pop(cid, None)
                return None
            return {**c["meta"], **c["extra"], "claimed": c["claimed"]}

    def append(self, cid: str, rec: dict) -> list[dict]:
        with self._lock:
            c = self._caps.get(cid)
            if not c:
                return []
            c["records"].append(rec)
            return list(c["records"])

    def set_if_absent(self, cid: str, field: str, value):
        with self._lock:
            c = self._caps.get(cid)
            if not c:
                return value
            return c["extra"].setdefault(field, value)

    def claim(self, cid: str) -> bool:
        with self._lock:
            c = self._caps.get(cid)
            if not c or c["claimed"]:
                return False
            c["claimed"] = True
            return True

    def delete(self, cid: str) -> None:
        with self._lock:
            self._caps.pop(cid, None)


class RedisCaptureStore:
    """Capture state in Redis, shared by every server process. Values are AES-256-GCM encrypted (they contain eye
    vectors) with a key derived from the store key, and expire with the capture."""

    def __init__(self, url: str, key: bytes, prefix: str = "eyeauth:cap"):
        import redis
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        self.r = redis.Redis.from_url(url)
        self.prefix = prefix
        k = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"eyeauth-capture-v1").derive(key)
        self._aes = AESGCM(k)

    def _k(self, cid: str, part: str) -> str:
        return f"{self.prefix}:{cid}:{part}"

    def _enc(self, obj) -> bytes:
        nonce = os.urandom(12)
        return nonce + self._aes.encrypt(nonce, json.dumps(obj, separators=(",", ":")).encode(), b"cap")

    def _dec(self, blob: bytes):
        return json.loads(self._aes.decrypt(blob[:12], blob[12:], b"cap"))

    @staticmethod
    def _pack(rec: dict) -> dict:
        out = {k: v for k, v in rec.items() if k != "vector"}
        if "vector" in rec:
            out["vector"] = base64.b64encode(np.asarray(rec["vector"], np.float32).tobytes()).decode()
        return out

    @staticmethod
    def _unpack(rec: dict) -> dict:
        if "vector" in rec:
            rec["vector"] = np.frombuffer(base64.b64decode(rec["vector"]), np.float32).copy()
        return rec

    def create(self, cid: str, meta: dict, ttl_s: float) -> None:
        self.r.set(self._k(cid, "m"), self._enc(meta), px=int(ttl_s * 1000))

    def get(self, cid: str) -> dict | None:
        p = self.r.pipeline()
        p.get(self._k(cid, "m")); p.get(self._k(cid, "c")); p.get(self._k(cid, "x"))
        m, c, x = p.execute()
        if m is None:
            return None
        meta = self._dec(m)
        if x is not None:
            meta.update(self._dec(x))
        meta["claimed"] = c is not None
        return meta

    def append(self, cid: str, rec: dict) -> list[dict]:
        ttl = self.r.pttl(self._k(cid, "m"))
        if ttl is None or ttl <= 0:
            return []
        p = self.r.pipeline()
        p.rpush(self._k(cid, "r"), self._enc(self._pack(rec))); p.pexpire(self._k(cid, "r"), ttl)
        p.lrange(self._k(cid, "r"), 0, -1)
        return [self._unpack(self._dec(b)) for b in p.execute()[2]]

    def set_if_absent(self, cid: str, field: str, value):
        ttl = max(1, self.r.pttl(self._k(cid, "m")) or 1)
        if self.r.set(self._k(cid, "x"), self._enc({field: value}), nx=True, px=ttl):
            return value
        cur = self.r.get(self._k(cid, "x"))
        return self._dec(cur).get(field, value) if cur is not None else value

    def claim(self, cid: str) -> bool:
        ttl = max(1, self.r.pttl(self._k(cid, "m")) or 1)
        return bool(self.r.set(self._k(cid, "c"), b"1", nx=True, px=ttl))

    def delete(self, cid: str) -> None:
        self.r.delete(*[self._k(cid, s) for s in ("m", "r", "c", "x")])

    def ping(self) -> bool:
        return bool(self.r.ping())


# ---------------------------------------------------------------------------------------------------------------
# capture sessions
# ---------------------------------------------------------------------------------------------------------------
class CaptureSessions:
    def __init__(self, pipeline, accounts, store=None, ttl_s: float = 60, max_frames: int = 200,
                 login_frames: int = 3, enroll_frames: int = 5):
        self.pipe, self.accounts = pipeline, accounts
        self.store = store or MemoryCaptureStore()
        self.ttl_s, self.max_frames = ttl_s, max_frames
        self.need = {"login": max(login_frames, pipeline.config.verify_frames_min),
                     "enroll": max(enroll_frames, pipeline.config.enroll_frames_min)}

    # ---- start -------------------------------------------------------------------------------------------------
    def start(self, purpose: str, user: str | None = None, variant: str | None = None,
              camera_label: str | None = None) -> dict:
        if purpose not in self.need:
            raise ValueError("purpose must be login or enroll")
        if self.pipe.config.block_virtual_cameras and is_virtual_camera(camera_label):
            return {"ok": False, "reason": Reason.VIRTUAL_CAMERA.value, "message": message(Reason.VIRTUAL_CAMERA)}
        cid = secrets.token_urlsafe(18)
        self.store.create(cid, {"purpose": purpose, "user": user, "variant": variant}, self.ttl_s)
        return {"ok": True, "capture_id": cid, "need": self.need[purpose]}

    # ---- policy ------------------------------------------------------------------------------------------------
    def _challenge_needed(self, purpose: str, mean_live: float) -> bool:
        cfg = self.pipe.config
        if cfg.active_liveness == "off":
            return False
        if cfg.active_liveness == "always":
            return True
        return purpose == "enroll" or cfg.level == "maximum" or mean_live < cfg.liveness_threshold + cfg.challenge_margin

    # ---- frames ------------------------------------------------------------------------------------------------
    def frame(self, cid: str, img, session_user: str | None, decide_lock=None) -> dict:
        """Analyse one frame (safe to call in parallel for the same capture); decide when the capture is complete.
        `decide_lock` serialises the final decision with other writers (e.g. the web app's lock)."""
        meta = self.store.get(cid)
        if meta is None:
            return {"done": True, "ok": False, "reason": "capture_expired", "message": "Capture expired. Try again."}
        if meta["purpose"] == "enroll" and meta["user"] != session_user:
            self.store.delete(cid)
            return {"done": True, "ok": False, "reason": "signed_out", "message": "Please sign in."}
        if meta.get("claimed"):                      # another frame already completed the capture
            return {"done": False, "finalizing": True, "progress": 1.0, "reason": "good", "hint": "Verifying…",
                    "face": True, "live": True}

        rec = self.pipe.analyse_frame(img)            # the expensive part: runs in parallel
        thumb = rec.pop("thumb", None)
        rec["fp"] = frame_fingerprint(thumb) if thumb is not None else None
        records = self.store.append(cid, rec)
        if not records:
            return {"done": True, "ok": False, "reason": "capture_expired", "message": "Capture expired. Try again."}

        cfg, purpose = self.pipe.config, meta["purpose"]
        need = self.need[purpose]
        faces = [r for r in records if r["face"]]
        window = faces[-max(need + 2, 5):]
        good = [r for r in window if "vector" in r]
        scores = [r["live"] for r in window]
        mean_live = float(np.mean(scores)) if scores else 0.0
        passive_ready = (len(good) >= need and mean_live >= cfg.liveness_threshold
                         and len(good) >= cfg.min_live_ratio * len(window))
        out = {"done": False, "reason": rec["reason"], "hint": HINTS.get(rec["reason"], "Adjust your position"),
               "face": rec["face"], "live": rec["reason"] == "good",
               "progress": round(min(len(good), need) / need, 3)}

        # frozen / injected still frames
        if longest_identical_run([r.get("fp") for r in records]) >= cfg.frozen_max:
            return self._decide(cid, meta, window, len(records), decide_lock, out, spoof=Reason.REPLAY_SUSPECTED)

        # head-turn challenge
        challenge = meta.get("challenge")
        if challenge is None and passive_ready and self._challenge_needed(purpose, mean_live):
            n = 2 if cfg.level == "maximum" else 1
            challenge = self.store.set_if_absent(cid, "challenge", {"dirs": pick_directions(n), "from": len(records)})
        if challenge is not None:
            since = records[challenge["from"]:]
            prog = challenge_progress([r.get("yaw") for r in since], challenge["dirs"], cfg.challenge_turn,
                                      cfg.challenge_frontal)
            info = {"steps": prog["steps"], "steps_done": prog["steps_done"], "direction": prog["direction"],
                    "phase": prog["phase"]}
            if not prog["complete"]:
                if len(since) > 120:                     # about 12 seconds without completing the challenge
                    return self._decide(cid, meta, window, len(records), decide_lock, out,
                                        spoof=Reason.CHALLENGE_FAILED)
                turn_hint = {"turn": f"Turn your head slowly to the {prog['direction']}",
                             "return": "Now look straight at the camera"}[prog["phase"]]
                return {**out, "challenge": info, "hint": turn_hint,
                        "progress": round(0.5 + 0.4 * prog["steps_done"] / prog["steps"], 3)}
            after = since[prog["completed_at"] + 1:]
            if sum(1 for r in after if "vector" in r) < cfg.challenge_frames_after:
                return {**out, "challenge": {**info, "phase": "settle"}, "hint": "Look straight at the camera",
                        "progress": 0.92}
        if passive_ready:
            return self._decide(cid, meta, window, len(records), decide_lock, out)
        if len(records) >= self.max_frames:
            self.store.delete(cid)
            return {**out, "done": True, "ok": False, "reason": "timeout",
                    "message": "Couldn't get a clear view. Check the light and try again."}
        return out

    def _decide(self, cid, meta, window, n_records, decide_lock, out, spoof: Reason | None = None) -> dict:
        if not self.store.claim(cid):                   # exactly one frame claims the decision
            return {**out, "finalizing": True, "progress": 1.0}
        analysis = self.pipe.combine(window, received=n_records)
        if spoof is not None:
            analysis.update(spoof=True, spoof_reason=spoof.value, vectors=analysis["vectors"][:0], usable=0)
        with (decide_lock or threading.Lock()):
            if meta["purpose"] == "login":
                result = self.accounts.login_face(analysis=analysis)
            else:
                result = self.accounts.add_face(meta["user"], meta["variant"], None, analysis=analysis)
        self.store.delete(cid)
        return {**out, **result, "done": True, "progress": 1.0}
