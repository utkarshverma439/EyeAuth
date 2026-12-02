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


"""HTTP API (FastAPI) tests with an injected pipeline: sessions, protections, rate limits, health, capture flow."""
import base64
import os

import cv2
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cryptography")

from fastapi.testclient import TestClient  # noqa: E402

from eyeauth.auth import AuthConfig, EyeAuthPipeline, TemplateStore  # noqa: E402
from eyeauth.auth.web.app import create_app  # noqa: E402
from eyeauth.inference import EyeBand  # noqa: E402
from tests.test_auth import FakeLiveness, FakeLocator, person  # noqa: E402
from tests.test_inference import _tiny_onnx  # noqa: E402

BASE = "http://127.0.0.1"


@pytest.fixture
def make_client(tmp_path):
    def make(**kw):
        cfg = AuthConfig(threshold=0.99, link_threshold=0.99, duplicate_threshold=0.9999, frame_consistency=0.95,
                         identify_margin=0.0, max_failures=3, active_liveness="off")
        pipe = EyeAuthPipeline(model=EyeBand(model_path=_tiny_onnx(tmp_path / "t.onnx")), locator=FakeLocator(),
                               liveness=FakeLiveness(), store=TemplateStore(tmp_path / "db.sqlite", os.urandom(32)),
                               config=cfg)
        app = create_app(pipeline=pipe, cookie_secure=False, allowed_hosts=["127.0.0.1", "localhost"], **kw)
        return TestClient(app, base_url=BASE)
    return make


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


def enc(img):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


def test_signup_cookie_profile_and_logout(client):
    r = client.post("/api/signup", json={"user": "alice", "password": "a long enough password"})
    assert r.status_code == 200 and r.json()["ok"] and "session" not in r.json()
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "samesite=strict" in cookie.lower()
    me = client.get("/api/me").json()
    assert me["user_id"] == "alice" and me["variants"] == []
    client.post("/api/logout", json={})
    assert client.get("/api/me").status_code == 401


def test_profile_changes_need_a_session(client):
    assert client.post("/api/capture/start", json={"purpose": "enroll", "variant": "Natural"}).status_code == 401
    assert client.post("/api/face/remove", json={"variant": "Natural"}).status_code == 401
    assert client.post("/api/password", json={"new": "whatever long pw"}).status_code == 401


def test_foreign_host_and_origin_are_refused(client):
    assert client.get("/api/config", headers={"host": "evil.example"}).status_code == 400
    r = client.post("/api/login", json={"user": "a", "password": "b"}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403


def test_security_headers_and_static_files(client):
    r = client.get("/")
    assert r.status_code == 200 and "Auvora EyeAuth" in r.text
    for h in ("content-security-policy", "x-content-type-options", "referrer-policy", "x-frame-options"):
        assert h in r.headers
    assert client.get("/auvora-mark.png").status_code == 200
    assert client.get("/api/check").status_code in (404, 405)


def test_rate_limit(make_client):
    with make_client(rate_limits={"auth": 3, "frames": 100, "other": 100}) as c:
        codes = [c.post("/api/login", json={"user": "x", "password": "y"}).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]


def test_bad_json_and_oversized_body(client):
    r = client.post("/api/login", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400
    r = client.post("/api/login", content=b"x", headers={"content-length": str(64 * 1024 * 1024)})
    assert r.status_code == 413


def test_health_and_readiness(client):
    assert client.get("/healthz").json() == {"ok": True}
    r = client.get("/readyz").json()
    assert r["ok"] and r["checks"]["database"] and r["checks"]["models"]


def test_metrics_endpoint(make_client):
    pytest.importorskip("prometheus_client")
    with make_client(metrics=True) as c:
        c.get("/api/config")
        text = c.get("/metrics").text
    assert "eyeauth_requests_total" in text


def test_capture_flow_sets_session(client):
    client.post("/api/signup", json={"user": "alice", "password": "a long enough password"})
    st = client.post("/api/capture/start", json={"purpose": "enroll", "variant": "Natural"}).json()
    assert st["ok"] and st["need"] == 5
    for f in person(1)(0, n=5):
        r = client.post("/api/capture/frame", json={"capture_id": st["capture_id"], "frame": enc(f)}).json()
    assert r["done"] and r["ok"]
    client.post("/api/logout", json={})
    st = client.post("/api/capture/start", json={"purpose": "login"}).json()
    for f in person(1)(4, n=3):
        resp = client.post("/api/capture/frame", json={"capture_id": st["capture_id"], "frame": enc(f)})
    r = resp.json()
    assert r["done"] and r["ok"] and r["user_id"] == "alice" and "session" not in r
    assert "HttpOnly" in resp.headers["set-cookie"]
    assert client.get("/api/me").json()["user_id"] == "alice"


def test_virtual_camera_refused_over_http(client):
    r = client.post("/api/capture/start", json={"purpose": "login", "camera_label": "OBS Virtual Camera"}).json()
    assert not r["ok"] and r["reason"] == "virtual_camera"
