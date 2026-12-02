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

"""Accounts: sign up with a password, sign in (password or face), sessions, profile changes.

Passwords are hashed with scrypt (N=2^14, r=8, p=1, 16-byte salt) and compared in constant time. Failed password
sign-ins count towards the same per-account lockout as failed face checks. Sessions are random 256-bit tokens; only
their SHA-256 hash is stored; they expire after `idle_s` without use or `max_age_s` in total.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os

from eyeauth.auth.pipeline import EyeAuthPipeline
from eyeauth.auth.reasons import Reason, message

_N, _R, _P = 2 ** 14, 8, 1
MIN_PASSWORD = 10
_DUMMY = None  # hash used to keep timing similar for unknown accounts


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored: str | None) -> bool:
    global _DUMMY
    if not stored:
        _DUMMY = _DUMMY or hash_password("dummy-password-for-timing")
        stored, real = _DUMMY, False
    else:
        real = True
    try:
        _, n, r, p, salt, dk = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got, base64.b64decode(dk)) and real
    except (ValueError, TypeError):
        return False


def password_problem(user_id: str, password: str) -> str | None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    if len(password) > 256:
        return "Password is too long."
    if password.strip().lower() == user_id.strip().lower():
        return "Password must not be the user name."
    return None


class AccountService:
    def __init__(self, pipeline: EyeAuthPipeline, idle_s: float = 30 * 60, max_age_s: float = 8 * 3600):
        self.pipe, self.store = pipeline, pipeline.store
        self.idle_s, self.max_age_s = idle_s, max_age_s

    def _fail(self, reason: Reason | None = None, text: str | None = None, **extra) -> dict:
        return {"ok": False, "reason": reason.value if reason else "invalid", "message": text or message(reason), **extra}

    def _session(self, user_id: str, method: str) -> dict:
        token = self.store.create_session(user_id, self.max_age_s)
        self.store.audit(user_id, "sign_in", "ok", method)
        return {"ok": True, "user_id": user_id, "session": token}

    # --- sign up / sign in -------------------------------------------------------------------------
    def signup(self, user_id: str, password: str) -> dict:
        user_id = self.pipe._check_user_id(user_id)
        problem = password_problem(user_id, password)
        if problem:
            return self._fail(text=problem, field="password")
        if not self.store.create_user(user_id, hash_password(password)):
            return self._fail(Reason.ALREADY_ENROLLED, "That user name is taken.", field="user")
        self.store.audit(user_id, "sign_up", "ok")
        return self._session(user_id, "password")

    def login_password(self, user_id: str, password: str) -> dict:
        user_id = self.pipe._check_user_id(user_id)
        if self.pipe._locked(user_id):
            self.store.audit(user_id, "sign_in", "rejected", "locked_out")
            return self._fail(Reason.LOCKED_OUT)
        if not verify_password(password or "", self.store.get_password_hash(user_id)):
            if self.store.user_exists(user_id):
                self.store.record_failure(user_id)
            self.store.audit(user_id, "sign_in", "rejected", "bad_password")
            return self._fail(text="User name or password is incorrect.")
        self.store.clear_failures(user_id)
        return self._session(user_id, "password")

    def login_face(self, frames=None, analysis: dict | None = None) -> dict:
        res = self.pipe.identify(frames, analysis=analysis)
        if not res["ok"]:
            return res
        out = self._session(res["user_id"], "face")
        return {**res, **out, "step_up_token": None}

    def logout(self, token: str | None) -> None:
        user = self.store.session_user(token, self.idle_s)
        self.store.delete_session(token)
        if user:
            self.store.audit(user, "sign_out", "ok")

    def current_user(self, token: str | None) -> str | None:
        return self.store.session_user(token, self.idle_s)

    # --- profile -----------------------------------------------------------------------------------
    def profile(self, user_id: str) -> dict:
        return {"user_id": user_id, "created_at": self.store.created_at(user_id),
                "has_password": bool(self.store.get_password_hash(user_id)),
                "variants": self.store.variant_names(user_id), "max_variants": self.pipe.config.max_variants,
                "variant_names": list(self.pipe.config.variant_names)}

    def change_password(self, user_id: str, current: str | None, new: str) -> dict:
        has = self.store.get_password_hash(user_id)
        if has and not verify_password(current or "", has):
            self.store.audit(user_id, "password", "rejected", "bad_password")
            return self._fail(text="Current password is incorrect.", field="current")
        problem = password_problem(user_id, new)
        if problem:
            return self._fail(text=problem, field="new")
        self.store.set_password_hash(user_id, hash_password(new))
        self.store.audit(user_id, "password", "ok", "changed" if has else "set")
        return {"ok": True, "message": "Password updated."}

    def add_face(self, user_id: str, variant: str, frames, analysis: dict | None = None) -> dict:
        # authorised by the signed-in session
        return self.pipe.add_variant(user_id, variant, frames, operator=True, analysis=analysis)

    def can_add_face(self, user_id: str, variant: str) -> dict | None:
        """Cheap pre-checks before a registration capture starts; None if it may proceed."""
        from eyeauth.auth.reasons import Reason
        variant = self.pipe._check_variant(variant)
        names = self.store.variant_names(user_id)
        if len(names) >= self.pipe.config.max_variants:
            return self._fail(Reason.VARIANT_LIMIT)
        if variant in names:
            return self._fail(Reason.VARIANT_EXISTS)
        return None

    def remove_face(self, user_id: str, variant: str) -> dict:
        names = self.store.variant_names(user_id)
        if variant not in names:
            return self._fail(Reason.VARIANT_NOT_FOUND)
        self.store.delete_variant(user_id, variant)
        self.store.audit(user_id, "delete_variant", "ok", variant)
        return {"ok": True, "message": "Face variant removed.", "variants": self.store.variant_names(user_id)}

    def delete_account(self, user_id: str, password: str | None) -> dict:
        has = self.store.get_password_hash(user_id)
        if has and not verify_password(password or "", has):
            return self._fail(text="Password is incorrect.", field="password")
        self.store.delete_user(user_id)
        self.store.audit(user_id, "delete_user", "ok")
        return {"ok": True, "message": "Account deleted."}
