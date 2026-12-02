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

"""Encrypted template store (SQLite), schema v2.

- users:     one row per account.
- variants:  up to N named face variants per user (e.g. "Natural", "Glasses", "Mask"). Each holds the eye vectors
             from its enrolment frames, AES-256-GCM encrypted. The user id and variant name are bound as associated
             data, so a record moved to another user or variant fails to decrypt.
- attempts:  failed verifications (for lockout).
- step_up:   short-lived single-use tokens issued by a successful verification; required to change variants.
             Only a SHA-256 hash of each token is stored.
- audit:     time, user, action, result, reason, score. Never images or vectors.
- users.pw_hash: scrypt password hash (accounts created with a password).

Backends: SQLite (a file path; local use, single process) or PostgreSQL (a postgresql:// URL; production, shared by
several server processes). The same SQL runs on both through a small adapter (PostgresDB).
- sessions:  web sign-in sessions; only a SHA-256 hash of each session token is stored.

A v1 database (one `templates` row per user) is migrated in place to a single variant called "Natural".
No photos are stored anywhere.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

DIM = 512
_AAD_V1 = b"eyeauth-template-v1:"
_AAD_V2 = b"eyeauth-variant-v2:"


def generate_key_file(path: str | Path) -> Path:
    """Create a new random 32-byte key (hex), readable only by the owner. Refuses to overwrite."""
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(os.urandom(32).hex() + "\n")
    return p


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY, created_at DOUBLE PRECISION NOT NULL, pw_hash TEXT);
CREATE TABLE IF NOT EXISTS variants (
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    name TEXT NOT NULL, n_vectors INTEGER NOT NULL, blob BYTEA NOT NULL, created_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (user_id, name));
CREATE TABLE IF NOT EXISTS attempts (user_id TEXT NOT NULL, ts DOUBLE PRECISION NOT NULL);
CREATE INDEX IF NOT EXISTS attempts_user_ts ON attempts(user_id, ts);
CREATE TABLE IF NOT EXISTS step_up (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires DOUBLE PRECISION NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
    ts DOUBLE PRECISION NOT NULL, user_id TEXT NOT NULL, action TEXT NOT NULL, result TEXT NOT NULL,
    reason TEXT, score DOUBLE PRECISION);
CREATE INDEX IF NOT EXISTS audit_user_ts ON audit(user_id, ts);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
    last_seen DOUBLE PRECISION NOT NULL, expires DOUBLE PRECISION NOT NULL);
"""


class _PgResult:
    def __init__(self, rows, rowcount):
        self._rows, self.rowcount = rows, rowcount

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def __iter__(self):
        return iter(self._rows)


class PostgresDB:
    """Minimal sqlite3-like facade over a psycopg connection pool, so TemplateStore's SQL runs on PostgreSQL.

    Translates `?` placeholders and `INSERT OR IGNORE`; every call runs in its own transaction from the pool."""

    def __init__(self, url: str, min_size: int = 1, max_size: int = 10):
        from psycopg_pool import ConnectionPool

        self.pool = ConnectionPool(url, min_size=min_size, max_size=max_size, open=True,
                                   kwargs={"autocommit": False})

    @staticmethod
    def _sql(sql: str) -> str:
        if "INSERT OR IGNORE" in sql:
            sql = sql.replace("INSERT OR IGNORE", "INSERT") + " ON CONFLICT DO NOTHING"
        return sql.replace("?", "%s")

    def execute(self, sql: str, params=()):
        with self.pool.connection() as conn:
            cur = conn.execute(self._sql(sql), tuple(params))
            rows = cur.fetchall() if cur.description else []
            rows = [tuple(bytes(v) if isinstance(v, memoryview) else v for v in r) for r in rows]
            return _PgResult(rows, cur.rowcount)

    def executescript(self, script: str):
        with self.pool.connection() as conn:
            for stmt in [x.strip() for x in script.split(";") if x.strip()]:
                conn.execute(stmt)

    def commit(self):  # each execute() already committed
        pass

    def close(self):
        self.pool.close()


class TemplateStore:
    """Encrypted store on SQLite (a file path; local use) or PostgreSQL (a `postgresql://` URL; production)."""

    def __init__(self, db_path: str | Path, key: bytes):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if len(key) != 32:
            raise ValueError("store key must be 32 bytes")
        self._aes = AESGCM(key)
        self._lock = threading.RLock()
        self.postgres = str(db_path).startswith(("postgresql://", "postgres://"))
        if self.postgres:
            self.db_path = None
            self.db = PostgresDB(str(db_path))
            self.db.executescript(PG_SCHEMA)
            return
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: every access goes through self._lock
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        if os.name == "posix":
            os.chmod(self.db_path, 0o600)
        with self._lock:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS variants (
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    name TEXT NOT NULL, n_vectors INTEGER NOT NULL, blob BLOB NOT NULL, created_at REAL NOT NULL,
                    PRIMARY KEY (user_id, name));
                CREATE TABLE IF NOT EXISTS attempts (user_id TEXT NOT NULL, ts REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS attempts_user_ts ON attempts(user_id, ts);
                CREATE TABLE IF NOT EXISTS step_up (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS audit (
                    ts REAL NOT NULL, user_id TEXT NOT NULL, action TEXT NOT NULL, result TEXT NOT NULL,
                    reason TEXT, score REAL);
            """)
            self._migrate_v1()
            cols = [r[1] for r in self.db.execute("PRAGMA table_info(users)")]
            if "pw_hash" not in cols:
                self.db.execute("ALTER TABLE users ADD COLUMN pw_hash TEXT")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created REAL NOT NULL,
                    last_seen REAL NOT NULL, expires REAL NOT NULL);
            """)
            self.db.commit()

    def ping(self) -> bool:
        with self._lock:
            return self.db.execute("SELECT 1").fetchone() is not None

    # --- encryption -------------------------------------------------------------------------------
    def _encrypt(self, user_id: str, name: str, vectors: np.ndarray) -> bytes:
        nonce = os.urandom(12)
        aad = _AAD_V2 + f"{user_id}\x00{name}".encode()
        return nonce + self._aes.encrypt(nonce, np.ascontiguousarray(vectors, np.float32).tobytes(), aad)

    def _decrypt(self, user_id: str, name: str, blob: bytes, n: int) -> np.ndarray:
        aad = _AAD_V2 + f"{user_id}\x00{name}".encode()
        raw = self._aes.decrypt(blob[:12], blob[12:], aad)
        return np.frombuffer(raw, np.float32).reshape(n, DIM).copy()

    def _migrate_v1(self) -> None:
        has_v1 = self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='templates'").fetchone()
        if not has_v1:
            return
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(attempts)")]
        for uid, n, blob, created in self.db.execute(
                "SELECT user_id, n_vectors, blob, created_at FROM templates").fetchall():
            raw = self._aes.decrypt(blob[:12], blob[12:], _AAD_V1 + uid.encode())  # wrong key -> raises
            vec = np.frombuffer(raw, np.float32).reshape(n, DIM)
            self.db.execute("INSERT OR IGNORE INTO users(user_id, created_at) VALUES (?,?)", (uid, created))
            self.db.execute("INSERT OR IGNORE INTO variants VALUES (?,?,?,?,?)",
                            (uid, "Natural", n, self._encrypt(uid, "Natural", vec), created))
        self.db.execute("DROP TABLE templates")
        if "success" in cols:  # v1 attempts table had a success column
            self.db.execute("ALTER TABLE attempts RENAME TO attempts_v1")
            self.db.execute("CREATE TABLE attempts (user_id TEXT NOT NULL, ts REAL NOT NULL)")
            self.db.execute("INSERT INTO attempts SELECT user_id, ts FROM attempts_v1 WHERE success=0")
            self.db.execute("DROP TABLE attempts_v1")
            self.db.execute("CREATE INDEX IF NOT EXISTS attempts_user_ts ON attempts(user_id, ts)")

    # --- users and variants -----------------------------------------------------------------------
    def user_exists(self, user_id: str) -> bool:
        with self._lock:
            return self.db.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone() is not None

    def create_user(self, user_id: str, pw_hash: str | None = None) -> bool:
        """Create an account; False if the name is taken."""
        with self._lock:
            cur = self.db.execute("INSERT OR IGNORE INTO users(user_id, created_at, pw_hash) VALUES (?,?,?)",
                                  (user_id, time.time(), pw_hash))
            self.db.commit()
            return cur.rowcount == 1

    def get_password_hash(self, user_id: str) -> str | None:
        with self._lock:
            row = self.db.execute("SELECT pw_hash FROM users WHERE user_id=?", (user_id,)).fetchone()
        return row[0] if row else None

    def set_password_hash(self, user_id: str, pw_hash: str) -> None:
        with self._lock:
            self.db.execute("UPDATE users SET pw_hash=? WHERE user_id=?", (pw_hash, user_id))
            self.db.commit()

    def created_at(self, user_id: str) -> float | None:
        with self._lock:
            row = self.db.execute("SELECT created_at FROM users WHERE user_id=?", (user_id,)).fetchone()
        return row[0] if row else None

    # --- sessions ---------------------------------------------------------------------------------
    def create_session(self, user_id: str, max_age_s: float) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock:
            self.db.execute("DELETE FROM sessions WHERE expires < ?", (now,))
            self.db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (_hash_token(token), user_id, now, now, now + max_age_s))
            self.db.commit()
        return token

    def session_user(self, token: str | None, idle_s: float) -> str | None:
        """The signed-in user for a session token, or None (unknown, expired or idle too long). Refreshes it."""
        if not token:
            return None
        now = time.time()
        with self._lock:
            row = self.db.execute("SELECT user_id, last_seen, expires FROM sessions WHERE token_hash=?",
                                  (_hash_token(token),)).fetchone()
            if not row or now > row[2] or now - row[1] > idle_s:
                if row:
                    self.db.execute("DELETE FROM sessions WHERE token_hash=?", (_hash_token(token),))
                    self.db.commit()
                return None
            self.db.execute("UPDATE sessions SET last_seen=? WHERE token_hash=?", (now, _hash_token(token)))
            self.db.commit()
        return row[0]

    def delete_session(self, token: str | None) -> None:
        if token:
            with self._lock:
                self.db.execute("DELETE FROM sessions WHERE token_hash=?", (_hash_token(token),))
                self.db.commit()

    def users(self) -> list[str]:
        """Accounts that have at least one face variant."""
        with self._lock:
            return [r[0] for r in self.db.execute(
                "SELECT user_id FROM users WHERE user_id IN (SELECT user_id FROM variants) ORDER BY user_id")]

    def variant_names(self, user_id: str) -> list[str]:
        with self._lock:
            return [r[0] for r in self.db.execute(
                "SELECT name FROM variants WHERE user_id=? ORDER BY created_at", (user_id,))]

    def add_variant(self, user_id: str, name: str, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, np.float32).reshape(-1, DIM)
        now = time.time()
        with self._lock:
            self.db.execute("INSERT OR IGNORE INTO users(user_id, created_at) VALUES (?,?)", (user_id, now))
            self.db.execute("INSERT INTO variants VALUES (?,?,?,?,?)",
                            (user_id, name, len(vectors), self._encrypt(user_id, name, vectors), now))
            self.db.commit()

    def get_variants(self, user_id: str) -> dict[str, np.ndarray]:
        with self._lock:
            rows = self.db.execute("SELECT name, blob, n_vectors FROM variants WHERE user_id=? ORDER BY created_at",
                                   (user_id,)).fetchall()
        return {name: self._decrypt(user_id, name, blob, n) for name, blob, n in rows}

    def all_variants(self):
        with self._lock:
            rows = self.db.execute("SELECT user_id, name, blob, n_vectors FROM variants").fetchall()
        for uid, name, blob, n in rows:
            yield uid, name, self._decrypt(uid, name, blob, n)

    def delete_variant(self, user_id: str, name: str) -> bool:
        with self._lock:
            cur = self.db.execute("DELETE FROM variants WHERE user_id=? AND name=?", (user_id, name))
            self.db.commit()
            return cur.rowcount > 0

    def delete_user(self, user_id: str) -> bool:
        with self._lock:
            self.db.execute("DELETE FROM variants WHERE user_id=?", (user_id,))
            self.db.execute("DELETE FROM attempts WHERE user_id=?", (user_id,))
            self.db.execute("DELETE FROM step_up WHERE user_id=?", (user_id,))
            self.db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
            cur = self.db.execute("DELETE FROM users WHERE user_id=?", (user_id,))
            self.db.commit()
            return cur.rowcount > 0

    # --- attempts / lockout -----------------------------------------------------------------------
    def record_failure(self, user_id: str) -> None:
        with self._lock:
            self.db.execute("INSERT INTO attempts VALUES (?,?)", (user_id, time.time()))
            self.db.commit()

    def clear_failures(self, user_id: str) -> None:
        with self._lock:
            self.db.execute("DELETE FROM attempts WHERE user_id=?", (user_id,))
            self.db.commit()

    def failures_since(self, user_id: str, since_ts: float) -> tuple[int, float | None]:
        with self._lock:
            row = self.db.execute("SELECT COUNT(*), MAX(ts) FROM attempts WHERE user_id=? AND ts>=?",
                                  (user_id, since_ts)).fetchone()
        return int(row[0]), row[1]

    # --- step-up tokens ---------------------------------------------------------------------------
    def issue_step_up(self, user_id: str, ttl_s: float) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self.db.execute("DELETE FROM step_up WHERE expires < ?", (time.time(),))
            self.db.execute("INSERT INTO step_up VALUES (?,?,?)", (_hash_token(token), user_id, time.time() + ttl_s))
            self.db.commit()
        return token

    def consume_step_up(self, user_id: str, token: str | None) -> bool:
        """True if the token was issued to this user, is unexpired, and has not been used. Single use."""
        if not token:
            return False
        with self._lock:
            cur = self.db.execute("DELETE FROM step_up WHERE token_hash=? AND user_id=? AND expires>=?",
                                  (_hash_token(token), user_id, time.time()))
            self.db.commit()
            return cur.rowcount == 1

    # --- audit ------------------------------------------------------------------------------------
    def audit(self, user_id: str, action: str, result: str, reason: str | None = None, score: float | None = None):
        with self._lock:
            self.db.execute("INSERT INTO audit VALUES (?,?,?,?,?,?)",
                            (time.time(), user_id, action, result, reason, score))
            self.db.commit()

    def audit_log(self, user_id: str | None = None, limit: int = 50) -> list[dict]:
        q, args = "SELECT ts, user_id, action, result, reason, score FROM audit", ()
        if user_id:
            q, args = q + " WHERE user_id=?", (user_id,)
        with self._lock:
            rows = self.db.execute(q + " ORDER BY ts DESC LIMIT ?", args + (limit,)).fetchall()
        return [dict(zip(("ts", "user_id", "action", "result", "reason", "score"), r)) for r in rows]

    def close(self):
        with self._lock:
            self.db.close()
