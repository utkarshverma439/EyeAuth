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

"""Auvora EyeAuth web service (FastAPI).

Local:       python -m eyeauth.auth.web                          (127.0.0.1:8765, SQLite, in-memory captures)
Production:  uvicorn eyeauth.auth.web.app:create_app --factory --host 0.0.0.0 --port 8000 --workers 4 \
                 --proxy-headers --forwarded-allow-ips <proxy IP>
             behind an HTTPS reverse proxy (see deploy/), with PostgreSQL and Redis.

Configuration (environment):
  EYEAUTH_DATABASE_URL   postgresql://… (production) or a SQLite path (default .cache/eyeauth.db)
  EYEAUTH_REDIS_URL      redis://… shares capture state and rate limits between worker processes (optional locally)
  EYEAUTH_ALLOWED_HOSTS  comma-separated host names served (default: 127.0.0.1,localhost)
  EYEAUTH_COOKIE_SECURE  1 = session cookie only over HTTPS (default: on unless every allowed host is local)
  EYEAUTH_LEVEL          standard | high | maximum
  EYEAUTH_RATE_LIMITS    "auth=20,frames=1200,other=300" requests per minute per client IP
  EYEAUTH_METRICS        1 = expose Prometheus metrics at /metrics
  EYEAUTH_THREADS        ONNX Runtime threads per worker (default 4)
  plus the model/key variables documented in docs/authentication.md.

Every worker process is stateless: accounts, sessions and lockouts live in the database; captures and rate limits
in Redis. Frames are decoded in memory and never stored or logged. Errors return generic messages only.
"""
from __future__ import annotations

import base64
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from eyeauth.auth.accounts import AccountService
from eyeauth.auth.capture import CaptureSessions, MemoryCaptureStore, RedisCaptureStore
from eyeauth.auth.config import AuthConfig
from eyeauth.auth.pipeline import EyeAuthPipeline, _store_key
from eyeauth.auth.reasons import Reason, message

STATIC = Path(__file__).resolve().parent / "static"
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/styles.css": ("styles.css", "text/css; charset=utf-8"), "/auvora-mark.png": ("auvora-mark.png", "image/png"),
         "/auvora-icon-32.png": ("auvora-icon-32.png", "image/png"),
         "/auvora-icon-180.png": ("auvora-icon-180.png", "image/png"),
         "/favicon.ico": ("auvora-icon-32.png", "image/png"),
         "/auvora-emblem.png": ("auvora-emblem.png", "image/png"),
         "/auvora-circuit-left.png": ("auvora-circuit-left.png", "image/png"),
         "/auvora-circuit-right.png": ("auvora-circuit-right.png", "image/png")}
COOKIE = "auvora_sid"
SESSION_MAX_AGE = 8 * 3600
MAX_BODY = 16 * 1024 * 1024
MAX_FRAME_BYTES = 3 * 1024 * 1024
CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; script-src 'self'; "
       "style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class BadRequest(ValueError):
    pass


class Unauthorised(Exception):
    pass


class TooMany(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------------------------------------------
def decode_frame(data_url) -> np.ndarray:
    if not isinstance(data_url, str):
        raise BadRequest("frame must be a data URL string")
    try:
        raw = base64.b64decode(data_url.split(",", 1)[-1], validate=True)
    except Exception:
        raise BadRequest("frame is not valid base64") from None
    if len(raw) > MAX_FRAME_BYTES:
        raise BadRequest("frame too large")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise BadRequest("frame is not a readable image")
    h, w = img.shape[:2]
    if max(h, w) > 1920:
        s = 1920 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------------------------------------------------------
# rate limiting (fixed one-minute windows per client IP and route group)
# ---------------------------------------------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, limits: dict[str, int], redis_url: str | None = None):
        self.limits = limits
        self._mem: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()
        self.r = None
        if redis_url:
            import redis
            self.r = redis.Redis.from_url(redis_url)

    def hit(self, group: str, client: str) -> bool:
        limit = self.limits.get(group, self.limits.get("other", 300))
        window = int(time.time() // 60)
        key = f"eyeauth:rl:{group}:{client}:{window}"
        if self.r is not None:
            p = self.r.pipeline()
            p.incr(key); p.expire(key, 120)
            return p.execute()[0] <= limit
        with self._lock:
            if len(self._mem) > 100_000:
                self._mem = {k: v for k, v in self._mem.items() if v[0] == window}
            w, n = self._mem.get(key, (window, 0))
            self._mem[key] = (window, n + 1)
            return n + 1 <= limit


def parse_limits(text: str | None) -> dict[str, int]:
    limits = {"auth": 20, "frames": 1200, "other": 300}
    for part in (text or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            limits[k.strip()] = int(v)
    return limits


# ---------------------------------------------------------------------------------------------------------------
# application service (framework-independent handlers)
# ---------------------------------------------------------------------------------------------------------------
class Service:
    def __init__(self, pipe: EyeAuthPipeline, capture_store=None):
        self.pipe, self.accounts, self.lock = pipe, AccountService(pipe, max_age_s=SESSION_MAX_AGE), threading.Lock()
        self.captures = CaptureSessions(pipe, self.accounts, store=capture_store)

    def user(self, sid):
        user = self.accounts.current_user(sid)
        if not user:
            raise Unauthorised()
        return user

    def config(self):
        c = self.pipe.config
        with self.lock:
            ident = self.pipe.identify_status()
        return {"level": c.level, "threshold": round(c.threshold, 4), "liveness_threshold": c.liveness_threshold,
                "max_variants": c.max_variants, "variant_names": list(c.variant_names), "identify": ident,
                "enroll_frames": self.captures.need["enroll"], "login_frames": self.captures.need["login"],
                "active_liveness": c.active_liveness}


# ---------------------------------------------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------------------------------------------
def _env_flag(name: str) -> bool | None:
    v = os.environ.get(name)
    return None if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def create_app(pipeline: EyeAuthPipeline | None = None, capture_store=None, allowed_hosts: list[str] | None = None,
               cookie_secure: bool | None = None, rate_limits: dict[str, int] | None = None,
               redis_url: str | None = None, metrics: bool | None = None) -> FastAPI:
    """Build the app. Arguments override the environment (tests inject a pipeline and stores)."""
    allowed_hosts = allowed_hosts or [h.strip() for h in os.environ.get("EYEAUTH_ALLOWED_HOSTS",
                                                                         "127.0.0.1,localhost").split(",") if h.strip()]
    if cookie_secure is None:
        cookie_secure = _env_flag("EYEAUTH_COOKIE_SECURE")
        if cookie_secure is None:
            cookie_secure = not set(allowed_hosts) <= LOCAL_HOSTS
    redis_url = redis_url if redis_url is not None else os.environ.get("EYEAUTH_REDIS_URL")
    metrics = metrics if metrics is not None else bool(_env_flag("EYEAUTH_METRICS"))
    limiter = RateLimiter(rate_limits or parse_limits(os.environ.get("EYEAUTH_RATE_LIMITS")), redis_url)
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipe = pipeline
        if pipe is None:
            level = os.environ.get("EYEAUTH_LEVEL")
            db = os.environ.get("EYEAUTH_DATABASE_URL") or os.environ.get("EYEAUTH_DB")
            pipe = EyeAuthPipeline(config=AuthConfig(level=level) if level else None, db_path=db,
                                   threads=int(os.environ.get("EYEAUTH_THREADS", "4")))
            pipe.warmup()
        store = capture_store
        if store is None:
            store = RedisCaptureStore(redis_url, _store_key(None)) if redis_url else MemoryCaptureStore()
        state["svc"] = Service(pipe, store)
        yield
        if pipeline is None:
            pipe.close()

    app = FastAPI(title="Auvora EyeAuth", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    m = None
    if metrics:
        from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
        reg = CollectorRegistry()
        m = {"req": Counter("eyeauth_requests_total", "HTTP requests", ["route", "status"], registry=reg),
             "dec": Counter("eyeauth_decisions_total", "Capture decisions", ["purpose", "reason"], registry=reg),
             "lat": Histogram("eyeauth_request_seconds", "Request latency", ["route"], registry=reg,
                              buckets=(.01, .025, .05, .1, .25, .5, 1, 2.5, 5))}

        @app.get("/metrics")
        def metrics_endpoint():
            return PlainTextResponse(generate_latest(reg).decode(), media_type=CONTENT_TYPE_LATEST)

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    @app.middleware("http")
    async def guard(request: Request, call_next):
        t0 = time.perf_counter()
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin is not None and (urlsplit(origin).hostname or "") not in allowed_hosts:
                return _json(403, {"ok": False, "reason": "bad_request", "message": "Cross-origin request refused."})
            try:
                n = int(request.headers.get("content-length") or 0)
            except ValueError:
                n = MAX_BODY + 1
            if n > MAX_BODY:
                return _json(413, {"ok": False, "reason": "bad_request", "message": "Request too large."})
        path = request.url.path
        group = "frames" if path == "/api/capture/frame" else \
            "auth" if path in ("/api/login", "/api/signup", "/api/capture/start", "/api/password",
                               "/api/account/delete") else "other"
        if path.startswith("/api/") and not limiter.hit(group, client_ip(request)):
            resp = _json(429, {"ok": False, "reason": "rate_limited", "message": "Too many requests. Wait a minute."})
        else:
            resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        resp.headers["Content-Security-Policy"] = CSP
        resp.headers["X-Frame-Options"] = "DENY"
        if cookie_secure:
            resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if m is not None:
            m["req"].labels(path if path in FILES or path.startswith("/api/") else "other", resp.status_code).inc()
            m["lat"].labels(path if path.startswith("/api/") else "static").observe(time.perf_counter() - t0)
        return resp

    def _json(code, body, session=None):
        resp = JSONResponse(body, status_code=code)
        if session is not None:
            if session:
                resp.set_cookie(COOKIE, session, max_age=SESSION_MAX_AGE, path="/", httponly=True, samesite="strict",
                                secure=cookie_secure)
            else:
                resp.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict", secure=cookie_secure)
        return resp

    def handle(fn, request: Request, body: dict | None):
        """Run a handler with uniform error handling. fn(svc, body, sid) -> (code, body, session)."""
        try:
            if body is not None and not isinstance(body, dict):
                raise BadRequest("JSON object expected")
            code, out, session = fn(state["svc"], body or {}, request.cookies.get(COOKIE))
            return _json(code, out, session)
        except Unauthorised:
            return _json(401, {"ok": False, "reason": "signed_out", "message": "Please sign in."}, "")
        except BadRequest as e:
            return _json(400, {"ok": False, "reason": "bad_request", "message": str(e)})
        except ValueError as e:
            text = str(e) if "must be" in str(e) else message(Reason.BAD_REQUEST)
            return _json(400, {"ok": False, "reason": "bad_request", "message": text})
        except Exception:
            return _json(500, {"ok": False, "reason": "error", "message": "Something went wrong. Try again."})

    async def body_of(request: Request):
        raw = await request.body()
        if len(raw) > MAX_BODY:
            raise BadRequest("Request too large.")
        if not raw:
            return {}
        import json
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return "invalid"

    def route(path, fn, method="POST"):
        if method == "GET":
            @app.get(path)
            def _get(request: Request):
                return handle(fn, request, None)
        else:
            @app.post(path)
            async def _post(request: Request):
                try:
                    body = await body_of(request)
                except BadRequest as e:
                    return _json(413, {"ok": False, "reason": "bad_request", "message": str(e)})
                if body == "invalid":
                    return _json(400, {"ok": False, "reason": "bad_request", "message": message(Reason.BAD_REQUEST)})
                from starlette.concurrency import run_in_threadpool
                return await run_in_threadpool(handle, fn, request, body)

    # ---- handlers -----------------------------------------------------------------------------------------
    def h_config(svc, b, sid):
        return 200, svc.config(), None

    def h_signup(svc, b, sid):
        with svc.lock:
            r = svc.accounts.signup(b.get("user", ""), b.get("password", ""))
        return 200, {k: v for k, v in r.items() if k != "session"}, r.get("session")

    def h_login(svc, b, sid):
        with svc.lock:
            r = svc.accounts.login_password(b.get("user", ""), b.get("password", ""))
        return 200, {k: v for k, v in r.items() if k != "session"}, r.get("session")

    def h_logout(svc, b, sid):
        with svc.lock:
            svc.accounts.logout(sid)
        return 200, {"ok": True}, ""

    def h_capture_start(svc, b, sid):
        purpose = b.get("purpose")
        label = b.get("camera_label") if isinstance(b.get("camera_label"), str) else None
        with svc.lock:
            if purpose == "enroll":
                user = svc.user(sid)
                variant = str(b.get("variant", ""))
                problem = svc.accounts.can_add_face(user, variant)
                if problem:
                    return 200, problem, None
                return 200, svc.captures.start("enroll", user, variant.strip(), camera_label=label), None
            return 200, svc.captures.start("login", camera_label=label), None

    def h_capture_frame(svc, b, sid):
        img = decode_frame(b.get("frame"))
        with svc.lock:
            user = svc.accounts.current_user(sid)
        # frames are analysed in parallel; only the final decision takes the lock
        r = svc.captures.frame(str(b.get("capture_id", "")), img, user, decide_lock=svc.lock)
        session = r.pop("session", None)
        r.pop("step_up_token", None)
        if m is not None and r.get("done"):
            m["dec"].labels("capture", r.get("reason", "unknown")).inc()
        return 200, r, session

    def h_me(svc, b, sid):
        with svc.lock:
            return 200, {"ok": True, **svc.accounts.profile(svc.user(sid))}, None

    def h_face_remove(svc, b, sid):
        with svc.lock:
            return 200, svc.accounts.remove_face(svc.user(sid), b.get("variant", "")), None

    def h_password(svc, b, sid):
        with svc.lock:
            return 200, svc.accounts.change_password(svc.user(sid), b.get("current"), b.get("new", "")), None

    def h_delete(svc, b, sid):
        with svc.lock:
            r = svc.accounts.delete_account(svc.user(sid), b.get("password"))
        return 200, r, ("" if r["ok"] else None)

    route("/api/config", h_config, "GET")
    route("/api/me", h_me, "GET")
    for path, fn in {"/api/signup": h_signup, "/api/login": h_login, "/api/logout": h_logout,
                     "/api/capture/start": h_capture_start, "/api/capture/frame": h_capture_frame,
                     "/api/face/remove": h_face_remove, "/api/password": h_password,
                     "/api/account/delete": h_delete}.items():
        route(path, fn)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/readyz")
    def readyz():
        svc = state.get("svc")
        checks = {"models": svc is not None}
        try:
            checks["database"] = bool(svc and svc.pipe.store.ping())
        except Exception:
            checks["database"] = False
        if svc is not None and hasattr(svc.captures.store, "ping"):
            try:
                checks["redis"] = svc.captures.store.ping()
            except Exception:
                checks["redis"] = False
        ok = all(checks.values())
        return JSONResponse({"ok": ok, "checks": checks}, status_code=200 if ok else 503)

    for path, (name, ctype) in FILES.items():
        def make(name=name, ctype=ctype):
            def static_file():
                return FileResponse(STATIC / name, media_type=ctype)
            return static_file
        app.get(path, include_in_schema=False)(make())

    return app
