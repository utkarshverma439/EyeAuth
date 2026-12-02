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


"""Production backends: PostgreSQL template store and Redis capture store.

Run when the servers are available (CI starts them as service containers):
    EYEAUTH_TEST_PG_URL=postgresql://postgres:pw@127.0.0.1:5432/eyeauth EYEAUTH_TEST_REDIS_URL=redis://127.0.0.1:6379/0 pytest
"""
import os
import time
import uuid

import numpy as np
import pytest

pytest.importorskip("cryptography")

PG = os.environ.get("EYEAUTH_TEST_PG_URL")
REDIS = os.environ.get("EYEAUTH_TEST_REDIS_URL")
pg_only = pytest.mark.skipif(not PG, reason="set EYEAUTH_TEST_PG_URL to test PostgreSQL")
redis_only = pytest.mark.skipif(not REDIS, reason="set EYEAUTH_TEST_REDIS_URL to test Redis")


@pytest.fixture
def pg_store():
    pytest.importorskip("psycopg")
    from eyeauth.auth.store import TemplateStore
    s = TemplateStore(PG, os.urandom(32))
    for t in ("sessions", "audit", "step_up", "attempts", "variants", "users"):
        s.db.execute(f"DELETE FROM {t}")
    yield s
    s.close()


@pg_only
def test_pg_store_round_trip(pg_store):
    s = pg_store
    assert s.create_user("alice", "hash") and not s.create_user("alice", "x")
    vec = np.random.default_rng(0).normal(size=(3, 512)).astype(np.float32)
    s.add_variant("alice", "Natural", vec)
    np.testing.assert_array_equal(s.get_variants("alice")["Natural"], vec)
    assert s.users() == ["alice"] and s.variant_names("alice") == ["Natural"]
    assert s.get_password_hash("alice") == "hash"
    t = s.create_session("alice", 60)
    assert s.session_user(t, 60) == "alice"
    s.delete_session(t)
    assert s.session_user(t, 60) is None
    s.record_failure("alice"); s.record_failure("alice")
    n, last = s.failures_since("alice", time.time() - 60)
    assert n == 2 and last > time.time() - 60
    tok = s.issue_step_up("alice", 60)
    assert s.consume_step_up("alice", tok) and not s.consume_step_up("alice", tok)
    s.audit("alice", "verify", "ok", None, 0.91)
    assert s.audit_log("alice")[0]["score"] == pytest.approx(0.91)
    assert s.delete_user("alice") and s.users() == []


@pg_only
def test_pg_full_flow(pg_store, tmp_path):
    from eyeauth.auth import AuthConfig, EyeAuthPipeline
    from eyeauth.auth.accounts import AccountService
    from eyeauth.inference import EyeBand
    from tests.test_auth import FakeLiveness, FakeLocator, person
    from tests.test_inference import _tiny_onnx
    cfg = AuthConfig(threshold=0.99, link_threshold=0.99, duplicate_threshold=0.9999, frame_consistency=0.95,
                     identify_margin=0.0, active_liveness="off")
    p = EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "t.onnx")), locator=FakeLocator(),
                        liveness=FakeLiveness(), store=pg_store, config=cfg)
    acc = AccountService(p)
    assert acc.signup("alice", "a long enough password")["ok"]
    assert acc.add_face("alice", "Natural", person(1)(0))["ok"]
    r = acc.login_face(person(1)(1))
    assert r["ok"] and r["user_id"] == "alice"
    assert not acc.login_face(person(2)(1))["ok"]


@redis_only
def test_redis_capture_store_shares_state_between_instances(tmp_path):
    pytest.importorskip("redis")
    from eyeauth.auth import AuthConfig, EyeAuthPipeline, TemplateStore
    from eyeauth.auth.accounts import AccountService
    from eyeauth.auth.capture import CaptureSessions, RedisCaptureStore
    from eyeauth.inference import EyeBand
    from tests.test_auth import FakeLiveness, FakeLocator, person
    from tests.test_inference import _tiny_onnx
    key = os.urandom(32)
    cfg = AuthConfig(threshold=0.99, link_threshold=0.99, duplicate_threshold=0.9999, frame_consistency=0.95,
                     identify_margin=0.0, active_liveness="off")
    p = EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "t.onnx")), locator=FakeLocator(),
                        liveness=FakeLiveness(), store=TemplateStore(tmp_path / "db.sqlite", key), config=cfg)
    acc = AccountService(p)
    acc.signup("alice", "a long enough password")
    acc.add_face("alice", "Natural", person(1)(0))
    prefix = f"eyeauth-test:{uuid.uuid4().hex}"
    a = CaptureSessions(p, acc, store=RedisCaptureStore(REDIS, key, prefix=prefix))   # two "server processes"
    b = CaptureSessions(p, acc, store=RedisCaptureStore(REDIS, key, prefix=prefix))
    cid = a.start("login")["capture_id"]
    f = person(1)(4, n=3)
    assert not a.frame(cid, f[0], None)["done"]
    assert not b.frame(cid, f[1], None)["done"]          # a different process continues the same capture
    r = a.frame(cid, f[2], None)
    assert r["done"] and r["ok"] and r["user_id"] == "alice"
    assert a.frame(cid, f[0], None)["reason"] == "capture_expired"
    raw = a.store.r.keys(f"{prefix}:*")
    assert raw == []                                        # removed after the decision


@redis_only
def test_redis_values_are_encrypted_and_claim_is_single():
    pytest.importorskip("redis")
    from eyeauth.auth.capture import RedisCaptureStore
    st = RedisCaptureStore(REDIS, os.urandom(32), prefix=f"eyeauth-test:{uuid.uuid4().hex}")
    st.create("c1", {"purpose": "login", "user": "alice", "variant": None}, 30)
    st.append("c1", {"face": True, "reason": "good", "live": 0.9, "vector": np.ones(512, np.float32)})
    for k in st.r.keys(f"{st.prefix}:*"):
        if st.r.type(k) == b"string":
            assert b"alice" not in st.r.get(k)
        else:
            assert all(b"good" not in v for v in st.r.lrange(k, 0, -1))
    assert st.claim("c1") and not st.claim("c1")
    st.delete("c1")
    assert st.get("c1") is None
