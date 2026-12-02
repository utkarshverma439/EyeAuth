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


"""Tests for the authentication pipeline (variants, step-up, liveness, lockout, store) with fakes."""
import os
import stat
import time

import numpy as np
import pytest

pytest.importorskip("cryptography")

from eyeauth.auth import AuthConfig, EyeAuthPipeline, EyeObservation, QualityError, Reason, TemplateStore  # noqa: E402
from eyeauth.auth.locator import check_quality  # noqa: E402
from eyeauth.auth.store import generate_key_file  # noqa: E402
from eyeauth.inference import EyeBand  # noqa: E402
from tests.test_inference import _tiny_onnx  # noqa: E402

OBS = EyeObservation((90.0, 110.0), (150.0, 110.0), 0.9, 60.0, 0.0, bbox=(60, 60, 180, 200), coverage=0.5)
SPOOF_MARK = 7   # a frame whose pixel [0, 0, 0] equals this is treated as a spoof by FakeLiveness


class FakeLocator:
    def __call__(self, img):
        if not img.any():
            raise QualityError("no_face")
        return OBS


class FakeLiveness:
    def score(self, img, bbox):
        return 0.1 if img[0, 0, 0] == SPOOF_MARK else 0.95


def person(seed):
    base = np.random.default_rng(seed).integers(30, 225, (1, 1, 3))

    def frames(k=0, n=3, spoof=False):
        out = []
        for i in range(n):
            noise = np.random.default_rng(seed * 1000 + k * 10 + i).normal(0, 4, (240, 240, 3))
            f = np.clip(base + noise, 0, 255).astype(np.uint8)
            if spoof:
                f[0, 0, 0] = SPOOF_MARK
            out.append(f)
        return out
    return frames


BLACK = [np.zeros((240, 240, 3), np.uint8)] * 3


@pytest.fixture
def pipe(tmp_path):
    cfg = AuthConfig(level="high", threshold=0.99, link_threshold=0.99, duplicate_threshold=0.99,
                     frame_consistency=0.95, max_failures=3, failure_window_s=60, lockout_s=60)
    p = EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "tiny.onnx")), locator=FakeLocator(),
                        liveness=FakeLiveness(), store=TemplateStore(tmp_path / "db.sqlite", os.urandom(32)), config=cfg)
    yield p
    p.close()


def test_register_then_login(pipe):
    alice, bob = person(1), person(2)
    r = pipe.register("alice", "Natural", alice(0))
    assert r["ok"] and r["reason"] == Reason.REGISTERED and r["variants"] == ["Natural"]
    ok = pipe.verify("alice", alice(1))
    assert ok["ok"] and ok["variant"] == "Natural" and ok["step_up_token"]
    bad = pipe.verify("alice", bob(0))
    assert not bad["ok"] and bad["reason"] == Reason.NO_MATCH and bad["attempts_left"] == 2


def test_cannot_register_existing_name_or_duplicate_eyes(pipe):
    alice = person(1)
    pipe.register("alice", "Natural", alice(0))
    assert pipe.register("alice", "Natural", alice(1))["reason"] == Reason.ALREADY_ENROLLED
    assert pipe.register("mallory", "Natural", alice(2))["reason"] == Reason.DUPLICATE


def test_add_variant_needs_fresh_single_use_step_up(pipe):
    alice = person(1)
    pipe.register("alice", "Natural", alice(0))
    assert pipe.add_variant("alice", "Glasses", alice(1))["reason"] == Reason.STEP_UP_REQUIRED
    assert pipe.add_variant("alice", "Glasses", alice(1), step_up_token="forged")["reason"] == Reason.STEP_UP_REQUIRED
    token = pipe.verify("alice", alice(2))["step_up_token"]
    r = pipe.add_variant("alice", "Glasses", alice(3), step_up_token=token)
    assert r["ok"] and r["variants"] == ["Natural", "Glasses"]
    assert pipe.add_variant("alice", "Mask", alice(4), step_up_token=token)["reason"] == Reason.STEP_UP_REQUIRED


def test_step_up_token_is_bound_to_the_user(pipe):
    alice, bob = person(1), person(2)
    pipe.register("alice", "Natural", alice(0))
    pipe.register("bob", "Natural", bob(0))
    bob_token = pipe.verify("bob", bob(1))["step_up_token"]
    assert pipe.add_variant("alice", "Glasses", alice(1), step_up_token=bob_token)["reason"] == Reason.STEP_UP_REQUIRED


def test_variant_must_be_the_same_person_and_limit_is_three(pipe):
    alice, bob = person(1), person(2)
    pipe.register("alice", "Natural", alice(0))
    tok = lambda: pipe.verify("alice", alice(9))["step_up_token"]
    assert pipe.add_variant("alice", "Glasses", bob(0), step_up_token=tok())["reason"] == Reason.NOT_SAME_PERSON
    assert pipe.add_variant("alice", "Natural", alice(1), step_up_token=tok())["reason"] == Reason.VARIANT_EXISTS
    assert pipe.add_variant("alice", "Glasses", alice(2), step_up_token=tok())["ok"]
    assert pipe.add_variant("alice", "Mask", alice(3), step_up_token=tok())["ok"]
    assert pipe.add_variant("alice", "Low light", alice(4), step_up_token=tok())["reason"] == Reason.VARIANT_LIMIT
    assert pipe.account("alice")["variants"] == ["Natural", "Glasses", "Mask"]


def test_operator_can_change_variants_without_step_up(pipe):
    alice = person(1)
    pipe.register("alice", "Natural", alice(0))
    assert pipe.add_variant("alice", "Glasses", alice(1), operator=True)["ok"]
    assert pipe.delete_variant("alice", "Glasses", operator=True)["ok"]
    assert pipe.account("alice")["variants"] == ["Natural"]


def test_liveness_failure_rejects_and_counts(pipe):
    alice = person(1)
    assert pipe.register("alice", "Natural", alice(0, spoof=True))["reason"] == Reason.LIVENESS_FAILED
    pipe.register("alice", "Natural", alice(0))
    r = pipe.verify("alice", alice(1, spoof=True))
    assert r["reason"] == Reason.LIVENESS_FAILED and r["attempts_left"] == 2


def test_mixed_people_in_frames_rejected(pipe):
    alice, bob = person(1), person(2)
    pipe.register("alice", "Natural", alice(0))
    mixed = alice(1, n=2) + bob(1, n=1)
    assert pipe.verify("alice", mixed)["reason"] == Reason.INCONSISTENT_FRAMES
    assert pipe.register("carol", "Natural", alice(5, n=2) + bob(2, n=1))["reason"] == Reason.INCONSISTENT_FRAMES


def test_bad_frames_do_not_count_and_need_minimum(pipe):
    alice = person(1)
    pipe.register("alice", "Natural", alice(0))
    for _ in range(5):
        r = pipe.verify("alice", BLACK)
        assert r["reason"] == Reason.NO_FACE and "attempts_left" not in r
    assert pipe.verify("alice", alice(1, n=2) + BLACK[:1])["reason"] == Reason.NO_FACE  # only 2 usable < 3
    assert pipe.verify("alice", alice(1))["ok"]


def test_lockout_and_expiry(pipe):
    alice, bob = person(1), person(2)
    pipe.register("alice", "Natural", alice(0))
    for _ in range(3):
        assert pipe.verify("alice", bob(0))["reason"] == Reason.NO_MATCH
    assert pipe.verify("alice", alice(1))["reason"] == Reason.LOCKED_OUT
    assert pipe.account("alice")["locked"]
    old = time.time() - 3600
    pipe.store.db.execute("UPDATE attempts SET ts=?", (old,))
    assert pipe.verify("alice", alice(1))["ok"]


def test_delete_needs_step_up_and_last_variant_deletes_account(pipe):
    alice = person(1)
    pipe.register("alice", "Natural", alice(0))
    assert pipe.delete_user("alice")["reason"] == Reason.STEP_UP_REQUIRED
    tok = pipe.verify("alice", alice(1))["step_up_token"]
    assert pipe.delete_variant("alice", "Natural", step_up_token=tok)["ok"]
    assert not pipe.account("alice")["exists"]
    assert pipe.verify("alice", alice(2))["reason"] == Reason.NOT_ENROLLED


def test_audit_has_no_vectors_or_images(pipe):
    pipe.register("alice", "Natural", person(1)(0))
    pipe.verify("alice", person(1)(1))
    log = pipe.store.audit_log()
    assert {r["action"] for r in log} >= {"register", "verify"}
    assert all(set(r) == {"ts", "user_id", "action", "result", "reason", "score"} for r in log)


def test_invalid_names_rejected(pipe):
    with pytest.raises(ValueError):
        pipe.verify("", person(1)(0))
    with pytest.raises(ValueError):
        pipe.register("x" * 65, "Natural", person(1)(0))
    with pytest.raises(ValueError):
        pipe.register("alice", "bad\nname", person(1)(0))


def test_store_encryption_binding_and_wrong_key(tmp_path):
    key = os.urandom(32)
    s = TemplateStore(tmp_path / "db.sqlite", key)
    vec = np.random.default_rng(0).normal(size=(3, 512)).astype(np.float32)
    s.add_variant("alice", "Natural", vec)
    np.testing.assert_array_equal(s.get_variants("alice")["Natural"], vec)
    blob = s.db.execute("SELECT blob FROM variants").fetchone()[0]
    assert vec.tobytes()[:64] not in blob
    s.db.execute("INSERT INTO variants VALUES ('alice', 'Glasses', 3, ?, 0)", (blob,))  # same blob, other variant
    with pytest.raises(Exception):
        s.get_variants("alice")
    s.close()
    with pytest.raises(Exception):
        TemplateStore(tmp_path / "db.sqlite", os.urandom(32)).get_variants("alice")


def test_v1_database_is_migrated(tmp_path):
    import sqlite3

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = os.urandom(32)
    vec = np.random.default_rng(1).normal(size=(2, 512)).astype(np.float32)
    db = sqlite3.connect(tmp_path / "v1.db")
    db.executescript("""CREATE TABLE templates (user_id TEXT PRIMARY KEY, n_vectors INTEGER NOT NULL, blob BLOB NOT NULL,
                        created_at REAL NOT NULL, updated_at REAL NOT NULL);
                        CREATE TABLE attempts (user_id TEXT NOT NULL, ts REAL NOT NULL, success INTEGER NOT NULL);""")
    nonce = os.urandom(12)
    blob = nonce + AESGCM(key).encrypt(nonce, vec.tobytes(), b"eyeauth-template-v1:utkarsh")
    db.execute("INSERT INTO templates VALUES ('utkarsh', 2, ?, 1, 1)", (blob,))
    db.execute("INSERT INTO attempts VALUES ('utkarsh', 5, 0)")
    db.commit(); db.close()
    s = TemplateStore(tmp_path / "v1.db", key)
    assert s.users() == ["utkarsh"] and s.variant_names("utkarsh") == ["Natural"]
    np.testing.assert_array_equal(s.get_variants("utkarsh")["Natural"], vec)
    assert s.failures_since("utkarsh", 0)[0] == 1


def test_key_file_is_private_and_never_overwritten(tmp_path):
    p = generate_key_file(tmp_path / "keys" / "store.key")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and len(bytes.fromhex(p.read_text().strip())) == 32
    with pytest.raises(FileExistsError):
        generate_key_file(p)


def test_quality_rules():
    kps = np.array([[100, 100], [160, 100], [130, 130], [110, 160], [150, 160]], np.float32)
    assert check_quality(kps, 0.9).eye_distance == 60.0
    for kp, score, reason in [(kps, 0.3, "low_confidence")]:
        with pytest.raises(QualityError) as e:
            check_quality(kp, score)
        assert e.value.reason == reason
    small = kps.copy(); small[1] = [110, 100]
    with pytest.raises(QualityError) as e:
        check_quality(small, 0.9)
    assert e.value.reason == "too_small"
    turned = kps.copy(); turned[2] = [158, 130]
    with pytest.raises(QualityError) as e:
        check_quality(turned, 0.9)
    assert e.value.reason == "head_turned"


def test_security_levels_are_ordered():
    from eyeauth.auth.config import SECURITY_LEVELS
    thr = [AuthConfig(level=l).threshold for l in ("standard", "high", "maximum")]
    assert thr == sorted(thr) and all(0 < t < 1 for t in thr)
    live = [SECURITY_LEVELS[l][1] for l in ("standard", "high", "maximum")]
    assert live == sorted(live)


def test_liveness_tolerates_one_noisy_frame_but_not_a_spoof(pipe):
    alice = person(1)
    pipe.register("alice", "Natural", alice(0))
    frames = alice(1, n=5)
    frames[0] = frames[0].copy(); frames[0][0, 0, 0] = SPOOF_MARK        # 1 of 5 frames looks fake
    r = pipe.verify("alice", frames)
    assert r["ok"] and r["frames"]["usable"] == 4                        # the noisy frame is not used
    many = alice(2, n=5)
    for f in many[:3]:
        f[0, 0, 0] = SPOOF_MARK                                          # 3 of 5 look fake
    assert pipe.verify("alice", many)["reason"] == Reason.LIVENESS_FAILED


# ---------- face-only login (1:N) ----------

def _id_pipe(tmp_path, **cfg):
    base = dict(level="high", threshold=0.99, link_threshold=0.99, duplicate_threshold=0.9999,
                frame_consistency=0.95, identify_margin=0.0, identify_max_failures=3)
    base.update(cfg)
    return EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "tiny.onnx")), locator=FakeLocator(),
                           liveness=FakeLiveness(), store=TemplateStore(tmp_path / "db.sqlite", os.urandom(32)),
                           config=AuthConfig(**base))


def test_identify_finds_the_right_account(tmp_path):
    p = _id_pipe(tmp_path)
    alice, bob = person(1), person(2)
    assert p.identify(alice(0))["reason"] == Reason.NO_ACCOUNTS
    p.register("alice", "Natural", alice(0))
    p.register("bob", "Natural", bob(0))
    r = p.identify(alice(5))
    assert r["ok"] and r["user_id"] == "alice" and r["step_up_token"] and r["accounts"] == 2
    r = p.identify(bob(5))
    assert r["ok"] and r["user_id"] == "bob"
    token = p.identify(alice(6))["step_up_token"]
    assert p.add_variant("alice", "Glasses", alice(7), step_up_token=token)["ok"]   # token works for that account
    p.close()


def test_identify_rejects_strangers_and_locks_globally(tmp_path):
    p = _id_pipe(tmp_path)
    p.register("alice", "Natural", person(1)(0))
    stranger = person(2)
    for _ in range(3):
        r = p.identify(stranger(0))
        assert not r["ok"] and r["reason"] == Reason.NOT_RECOGNISED and r["user_id"] is None
    assert p.identify(person(1)(1))["reason"] == Reason.IDENTIFY_UNAVAILABLE   # face-only login paused
    assert p.verify("alice", person(1)(1))["ok"]                                 # user-name login still works
    p.close()


def test_identify_refuses_ambiguous_match(tmp_path):
    p = _id_pipe(tmp_path, identify_margin=1.99)   # larger than any possible gap between two cosines
    p.register("alice", "Natural", person(1)(0))
    p.register("bob", "Natural", person(2)(0))
    assert p.identify(person(1)(3))["reason"] == Reason.AMBIGUOUS
    p.close()


def test_identify_respects_account_lockout(tmp_path):
    p = _id_pipe(tmp_path, max_failures=2)
    alice = person(1)
    p.register("alice", "Natural", alice(0))
    for _ in range(2):
        p.verify("alice", person(2)(0))
    assert p.identify(alice(1))["reason"] == Reason.LOCKED_OUT
    p.close()


def test_identify_thresholds_grow_with_accounts_and_stop_above_limit():
    cfg = AuthConfig(level="high")
    t = [cfg.identify_threshold(n) for n in (1, 10, 11, 50, 51, 100)]
    assert t == sorted(t) and all(x >= cfg.threshold for x in t)
    assert cfg.identify_threshold(101) is None
    assert AuthConfig(level="maximum").identify_threshold(1) >= AuthConfig(level="maximum").threshold
