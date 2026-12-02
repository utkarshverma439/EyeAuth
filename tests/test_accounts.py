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


"""Accounts (passwords, sessions) and the web app routes, with fakes and a tiny generated ONNX model."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("cryptography")

from eyeauth.auth import AuthConfig, EyeAuthPipeline, EyeObservation, QualityError, TemplateStore  # noqa: E402
from eyeauth.auth.accounts import AccountService, hash_password, verify_password  # noqa: E402
from eyeauth.inference import EyeBand  # noqa: E402
from tests.test_auth import FakeLiveness, FakeLocator, person  # noqa: E402
from tests.test_inference import _tiny_onnx  # noqa: E402


@pytest.fixture
def pipe(tmp_path):
    cfg = AuthConfig(level="high", threshold=0.99, link_threshold=0.99, duplicate_threshold=0.9999,
                     frame_consistency=0.95, identify_margin=0.0, max_failures=3, active_liveness="off")
    p = EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "tiny.onnx")), locator=FakeLocator(),
                        liveness=FakeLiveness(), store=TemplateStore(tmp_path / "db.sqlite", os.urandom(32)), config=cfg)
    yield p
    p.close()


def test_password_hashing():
    h = hash_password("correct horse battery")
    assert h.startswith("scrypt$") and "correct" not in h
    assert verify_password("correct horse battery", h)
    assert not verify_password("wrong password!!", h)
    assert not verify_password("anything", None)
    assert hash_password("same password") != hash_password("same password")   # salted


def test_signup_login_logout_and_sessions(pipe):
    acc = AccountService(pipe)
    assert acc.signup("alice", "short")["ok"] is False
    assert acc.signup("alice", "alice")["ok"] is False
    r = acc.signup("alice", "a long enough password")
    assert r["ok"] and r["session"]
    assert acc.signup("alice", "another long password")["ok"] is False          # name taken
    assert acc.current_user(r["session"]) == "alice"
    acc.logout(r["session"])
    assert acc.current_user(r["session"]) is None
    assert acc.login_password("alice", "wrong password!!")["ok"] is False
    s = acc.login_password("alice", "a long enough password")
    assert s["ok"] and acc.current_user(s["session"]) == "alice"
    assert acc.login_password("nobody", "a long enough password")["message"] == "User name or password is incorrect."


def test_password_failures_lock_the_account(pipe):
    acc = AccountService(pipe)
    acc.signup("alice", "a long enough password")
    for _ in range(3):
        acc.login_password("alice", "wrong password!!")
    assert acc.login_password("alice", "a long enough password")["reason"] == "locked_out"


def test_session_idle_expiry(pipe):
    acc = AccountService(pipe, idle_s=60)
    tok = acc.signup("alice", "a long enough password")["session"]
    pipe.store.db.execute("UPDATE sessions SET last_seen=?", (time.time() - 3600,))
    assert acc.current_user(tok) is None


def test_profile_face_variants_and_face_login(pipe):
    acc = AccountService(pipe)
    acc.signup("alice", "a long enough password")
    alice, bob = person(1), person(2)
    assert acc.add_face("alice", "Natural", alice(0))["ok"]                 # first look: no link check needed
    assert acc.add_face("alice", "Glasses", bob(0))["reason"] == "not_same_person"
    assert acc.add_face("alice", "Glasses", alice(1))["ok"]
    assert acc.profile("alice")["variants"] == ["Natural", "Glasses"]
    r = acc.login_face(alice(2))
    assert r["ok"] and r["user_id"] == "alice" and acc.current_user(r["session"]) == "alice"
    assert acc.login_face(bob(3))["ok"] is False
    assert acc.remove_face("alice", "Glasses")["variants"] == ["Natural"]


def test_change_password_and_delete_account(pipe):
    acc = AccountService(pipe)
    acc.signup("alice", "a long enough password")
    assert acc.change_password("alice", "wrong", "new long password 1")["ok"] is False
    assert acc.change_password("alice", "a long enough password", "new long password 1")["ok"]
    assert acc.login_password("alice", "new long password 1")["ok"]
    assert acc.delete_account("alice", "nope")["ok"] is False
    assert acc.delete_account("alice", "new long password 1")["ok"]
    assert not pipe.store.user_exists("alice")


# ---------- HTTP server ----------

# ---------- streaming capture sessions ----------

def _caps(pipe):
    from eyeauth.auth.capture import CaptureSessions
    acc = AccountService(pipe)
    return acc, CaptureSessions(pipe, acc)


def test_capture_login_completes_after_three_good_frames(pipe):
    acc, caps = _caps(pipe)
    acc.signup("alice", "a long enough password")
    alice = person(1)
    acc.add_face("alice", "Natural", alice(0))
    cid = caps.start("login")["capture_id"]
    frames = alice(1, n=3)
    r1 = caps.frame(cid, frames[0], None)
    r2 = caps.frame(cid, frames[1], None)
    assert not r1["done"] and not r2["done"] and r2["progress"] > r1["progress"]
    r3 = caps.frame(cid, frames[2], None)
    assert r3["done"] and r3["ok"] and r3["user_id"] == "alice" and r3["session"]
    assert caps.frame(cid, frames[0], None)["reason"] == "capture_expired"     # single use


def test_capture_spoof_never_completes(pipe):
    acc, caps = _caps(pipe)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    cid = caps.start("login")["capture_id"]
    out = None
    for i in range(12):
        f = person(1)(2 + i, n=1)[0]
        if i % 3:                       # two of every three frames look fake
            f[0, 0, 0] = 7
        out = caps.frame(cid, f, None)
        assert not out.get("ok")
    assert not out["done"] or out["reason"] == "timeout"


def test_capture_bad_frames_give_hints(pipe):
    _, caps = _caps(pipe)
    cid = caps.start("login")["capture_id"]
    r = caps.frame(cid, np.zeros((240, 240, 3), np.uint8), None)
    assert not r["done"] and r["reason"] == "no_face" and r["hint"]


def test_capture_enroll_is_bound_to_the_user(pipe):
    acc, caps = _caps(pipe)
    acc.signup("alice", "a long enough password")
    cid = caps.start("enroll", "alice", "Natural")["capture_id"]
    assert caps.frame(cid, person(1)(0, n=1)[0], "mallory")["reason"] == "signed_out"
    cid = caps.start("enroll", "alice", "Natural")["capture_id"]
    res = None
    for f in person(1)(3, n=5):
        res = caps.frame(cid, f, "alice")
    assert res["done"] and res["ok"] and acc.profile("alice")["variants"] == ["Natural"]
    assert acc.can_add_face("alice", "Natural")["reason"] == "variant_exists"


def test_capture_parallel_frames_decide_exactly_once(pipe):
    from concurrent.futures import ThreadPoolExecutor
    acc, caps = _caps(pipe)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    cid = caps.start("login")["capture_id"]
    frames = person(1)(7, n=6)
    with ThreadPoolExecutor(6) as ex:
        results = list(ex.map(lambda f: caps.frame(cid, f, None), frames))
    decided = [r for r in results if r["done"] and r.get("ok")]
    assert len(decided) == 1 and decided[0]["user_id"] == "alice"
    assert not any(r["done"] and not r.get("ok") for r in results)      # no spurious failure from the race



# ---------- active anti-spoofing ----------

TURN = {251: 0.32, 253: -0.32}          # pixel marker -> signed yaw (positive = the person's left); test images
                                         # never reach these values (base 30-225 plus small noise)


class YawLocator:
    """Fake detector whose head turn is set by pixel [0, 1, 0] of the frame (251 left, 253 right, else frontal)."""

    def __call__(self, img):
        if not img.any():
            raise QualityError("no_face")
        yaw = TURN.get(int(img[0, 1, 0]), 0.0)
        if abs(yaw) > 0.3:
            raise QualityError("head_turned", yaw=yaw, bbox=(60, 60, 180, 200))
        return EyeObservation((90.0, 110.0), (150.0, 110.0), 0.9, 60.0, abs(yaw), bbox=(60, 60, 180, 200),
                              coverage=0.5, yaw_signed=yaw)


def _turned(frame, code):
    f = frame.copy()
    f[0, 1, 0] = code
    return f


@pytest.fixture
def ap_pipe(tmp_path):
    def make(**kw):
        cfg = AuthConfig(level=kw.pop("level", "high"), threshold=0.99, link_threshold=0.99,
                         duplicate_threshold=0.9999, frame_consistency=0.95, identify_margin=0.0, **kw)
        return EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "tiny.onnx")), locator=YawLocator(),
                               liveness=FakeLiveness(), store=TemplateStore(tmp_path / f"{len(kw)}.sqlite", os.urandom(32)),
                               config=cfg)
    return make


def _run(caps, cid, frames, user=None):
    out = None
    for f in frames:
        out = caps.frame(cid, f, user)
        if out["done"]:
            return out
    return out


def _frames(k, codes, who=1):
    """Frames of the same synthetic person (`who`), variation k; codes mark turned frames."""
    base = person(who)(k, n=len(codes))
    return [_turned(f, c) if c else f for f, c in zip(base, codes)]


def test_registration_always_needs_the_head_turn(ap_pipe):
    from eyeauth.auth.capture import CaptureSessions
    p = ap_pipe(active_liveness="adaptive")
    acc = AccountService(p); caps = CaptureSessions(p, acc)
    acc.signup("alice", "a long enough password")
    cid = caps.start("enroll", "alice", "Natural")["capture_id"]
    r = _run(caps, cid, person(1)(0, n=6), "alice")
    assert not r["done"] and r["challenge"]["steps"] == 1           # passive part done, challenge issued
    d = r["challenge"]["direction"]
    code = 251 if d == "left" else 253
    wrong = 253 if code == 251 else 251
    r = _run(caps, cid, _frames(2, [wrong, 0]), "alice")
    assert not r["done"] and r["challenge"]["steps_done"] == 0      # turning the wrong way does not count
    r = _run(caps, cid, _frames(3, [code, 0, 0, 0]), "alice")
    assert r["done"] and r["ok"], r
    assert acc.profile("alice")["variants"] == ["Natural"]


def test_login_skips_challenge_when_passive_liveness_is_clear(ap_pipe):
    from eyeauth.auth.capture import CaptureSessions
    p = ap_pipe(active_liveness="adaptive")
    acc = AccountService(p); caps = CaptureSessions(p, acc)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    r = _run(caps, caps.start("login")["capture_id"], person(1)(4, n=3))
    assert r["done"] and r["ok"] and r["user_id"] == "alice"       # FakeLiveness 0.95 is far above 0.60 + 0.20


def test_maximum_level_needs_two_opposite_turns(ap_pipe):
    from eyeauth.auth.capture import CaptureSessions
    p = ap_pipe(active_liveness="adaptive", level="maximum")
    acc = AccountService(p); caps = CaptureSessions(p, acc)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    cid = caps.start("login")["capture_id"]
    r = _run(caps, cid, person(1)(5, n=3))
    dirs = [r["challenge"]["direction"]]
    assert r["challenge"]["steps"] == 2
    code = 251 if dirs[0] == "left" else 253
    r = _run(caps, cid, _frames(6, [code, 0]))
    assert r["challenge"]["steps_done"] == 1 and r["challenge"]["direction"] != dirs[0]
    code2 = 251 if r["challenge"]["direction"] == "left" else 253
    r = _run(caps, cid, _frames(7, [code2, 0, 0, 0]))
    assert r["done"] and r["ok"]


def test_frozen_frames_are_rejected_as_replay(ap_pipe):
    from eyeauth.auth.capture import CaptureSessions
    p = ap_pipe(active_liveness="off")
    acc = AccountService(p); caps = CaptureSessions(p, acc)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    still = person(1)(8, n=1)[0]
    r = _run(caps, caps.start("login")["capture_id"], [still, still, still])   # the same image three times
    assert r["done"] and not r["ok"] and r["reason"] == "replay_suspected"


def test_virtual_camera_is_refused(ap_pipe):
    from eyeauth.auth.capture import CaptureSessions
    p = ap_pipe()
    caps = CaptureSessions(p, AccountService(p))
    assert caps.start("login", camera_label="OBS Virtual Camera")["reason"] == "virtual_camera"
    assert caps.start("login", camera_label="FaceTime HD Camera (Built-in)")["ok"]


def test_challenge_logic_and_fingerprints():
    from eyeauth.auth.antispoof import challenge_progress, longest_identical_run
    assert challenge_progress([0, 0.3, 0.0], ["left"])["complete"]
    assert not challenge_progress([0, -0.3, 0.0], ["left"])["complete"]                 # wrong way
    assert not challenge_progress([0, 0.3, 0.3], ["left"])["complete"]                  # never came back
    assert challenge_progress([0.3, 0.0, -0.3, 0.05], ["left", "right"])["completed_at"] == 3
    assert longest_identical_run(["a", "a", None, "a", "b"]) == 3



def test_person_swap_during_the_challenge_is_refused(ap_pipe):
    from eyeauth.auth.capture import CaptureSessions
    p = ap_pipe(active_liveness="always")
    acc = AccountService(p); caps = CaptureSessions(p, acc)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    cid = caps.start("login")["capture_id"]
    r = _run(caps, cid, person(1)(9, n=3))                          # alice, frontal
    code = 251 if r["challenge"]["direction"] == "left" else 253
    r = _run(caps, cid, _frames(10, [code, 0, 0, 0], who=2))         # someone else finishes the challenge
    assert r["done"] and not r["ok"] and r["reason"] == "inconsistent_frames"
