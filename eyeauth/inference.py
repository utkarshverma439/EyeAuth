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
#
# The ARCFACE eye coordinates below come from the InsightFace 112x112 alignment template (MIT-licensed code,
# InsightFace Contributors); see THIRD_PARTY_NOTICES.md.

"""Inference: verify a person from the eye region only (for masked or covered lower faces).

Loads an eye-band ONNX model (plain, or AES-256-GCM encrypted and decrypted in memory), turns a photo plus its
two eye centres into a unit 512-d identity vector, and compares two vectors with a cosine threshold.

Model file resolution (first match wins):
  1. the `model_path` argument
  2. the EYEAUTH_MODEL environment variable
  3. models/eyeband_ir50_v0.1.onnx, then models/eyeband_ir50_v0.1.onnx.enc (repository checkout)
Model weights are NOT shipped with this repository; see models/README.md.

Integrity: pass `expected_sha256=` (or set EYEAUTH_MODEL_SHA256) to refuse a model file whose SHA-256 differs.
Encrypted models need the key in EYEAUTH_MODEL_KEY (64 hex characters) or `key=`. Never commit keys.

    from eyeauth.inference import EyeBand
    eb = EyeBand()
    print(eb.verify(img_a, eyes_a, img_b, eyes_b))   # eyes = ((left_x, left_y), (right_x, right_y))
    # {'cosine': 0.78, 'score': 99.9, 'match': True}

CLI:
    python -m eyeauth.inference compare a.jpg b.jpg --eyes 120,140,190,138 --eyes 98,120,170,121
    python -m eyeauth.inference encrypt model.onnx model.onnx.enc   # new random key, printed once

Needs: numpy, opencv-python-headless, onnxruntime (+ cryptography for encrypted models).
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
PLAIN_FILE = MODELS_DIR / "eyeband_ir50_v0.1.onnx"      # unencrypted model (not distributed; see models/README.md)
MODEL_FILE = MODELS_DIR / "eyeband_ir50_v0.1.onnx.enc"  # encrypted model: needs the key
MAGIC = b"EYEBAND1"  # file layout: MAGIC | 12-byte nonce | AES-256-GCM ciphertext+tag

# Thresholds on cosine similarity for the v0.1 model, chosen on CelebA validation identities (never used in
# training or testing). A different model needs its own calibration (python -m eyeauth.evaluate).
THRESHOLD_STRICT = 0.3083    # <= 0.1% false accepts on validation: use this for authentication
_SCORE_W, _SCORE_B = 17.9851, -3.4911  # 0-100 display score (logistic fit on validation scores)

# --- preprocessing: must match training exactly ---------------------------------------------------------
_ARCFACE_EYES = np.array([[38.2946, 51.6963], [73.5318, 51.5014]], dtype=np.float32)  # float32 as in training
_SIZE, _BAND_TOP, _BAND_BOTTOM, _FILL = 112, 30, 74, 128


def _similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform src -> dst (Umeyama, no reflection), 2x3 float32."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    var_s = (s ** 2).sum() / len(src)
    if var_s < 1e-12:
        raise ValueError("the two eye points are identical")
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    r = u @ np.diag(sign) @ vt
    scale = (sig * sign).sum() / var_s
    return np.hstack([scale * r, (mu_d - scale * r @ mu_s)[:, None]]).astype(np.float32)


def eye_band(image_bgr: np.ndarray, left_eye, right_eye) -> np.ndarray:
    """112x112 eye band: aligned on the two eye centres, everything outside rows 30-74 grey.
    left_eye is the eye with the smaller x in the image."""
    m = _similarity(np.array([left_eye, right_eye], np.float32), _ARCFACE_EYES)
    out = cv2.warpAffine(image_bgr, m, (_SIZE, _SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[:_BAND_TOP] = _FILL
    out[_BAND_BOTTOM:] = _FILL
    return out


def _to_input(band_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    return ((rgb / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v if n == 0.0 else v / n


# --- encryption ------------------------------------------------------------------------------------------
def read_key_file(path: str | Path) -> str:
    """Key file: 64 hex characters (whitespace ignored). Refuses files readable by other users on POSIX."""
    p = Path(path).expanduser()
    if os.name == "posix" and p.stat().st_mode & 0o077:
        raise PermissionError(f"key file {p} is readable by other users; run: chmod 600 {p}")
    return p.read_text().strip()


def _parse_key(key: str | bytes | None) -> bytes:
    if key is None:
        key = os.environ.get("EYEAUTH_MODEL_KEY")
        if not key and os.environ.get("EYEAUTH_MODEL_KEY_FILE"):
            key = read_key_file(os.environ["EYEAUTH_MODEL_KEY_FILE"])
    if not key:
        raise RuntimeError("no key: set EYEAUTH_MODEL_KEY (64 hex characters), EYEAUTH_MODEL_KEY_FILE, or pass key=")
    raw = bytes.fromhex(key.strip()) if isinstance(key, str) else key
    if len(raw) != 32:
        raise ValueError("the key must be 32 bytes (64 hex characters)")
    return raw


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_integrity(data: bytes, expected_sha256: str | None) -> None:
    expected = expected_sha256 or os.environ.get("EYEAUTH_MODEL_SHA256")
    if expected and sha256_of(data) != expected.strip().lower():
        raise ValueError("model file SHA-256 does not match the expected value; refusing to load it")


def decrypt_model(path: str | Path = MODEL_FILE, key: str | bytes | None = None) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    blob = Path(path).read_bytes()
    if not blob.startswith(MAGIC):
        raise ValueError(f"{path} is not an eyeband encrypted model")
    nonce, ct = blob[len(MAGIC):len(MAGIC) + 12], blob[len(MAGIC) + 12:]
    aes = AESGCM(_parse_key(key))  # outside the try: a missing or malformed key gets its own message
    try:
        return aes.decrypt(nonce, ct, MAGIC)
    except Exception:
        raise ValueError("wrong key or corrupted model file") from None


def encrypt_model(src: str | Path, dst: str | Path, key: str | bytes | None = None) -> str:
    """Encrypt an ONNX file. Without a key a new random one is made. Returns the key as hex."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    raw = os.urandom(32) if key is None else _parse_key(key)
    nonce = os.urandom(12)
    Path(dst).write_bytes(MAGIC + nonce + AESGCM(raw).encrypt(nonce, Path(src).read_bytes(), MAGIC))
    return raw.hex()


# --- model -----------------------------------------------------------------------------------------------
def default_providers() -> list:
    """Fastest available ONNX Runtime provider, then CPU: CUDA (NVIDIA GPU), Core ML (Apple silicon), DirectML
    (Windows GPU). EYEAUTH_ACCEL=cpu forces the CPU.

    On the v0.1 model Core ML matched the CPU output to cosine 0.99998 and was about 30x faster (12 ms vs 363 ms
    for band + mirror), so the calibrated thresholds apply unchanged. Check parity the same way for other providers.
    """
    import onnxruntime as ort

    if os.environ.get("EYEAUTH_ACCEL", "").lower() == "cpu":
        return ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    for name, opts in (("CUDAExecutionProvider", {}), ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}),
                       ("DmlExecutionProvider", {})):
        if name in available:
            return [(name, opts) if opts else name, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class EyeBand:
    """Eye-band embedder. Resolves the model file as described in the module docstring."""

    def __init__(self, key: str | bytes | None = None, model_path: str | Path | None = None, threads: int = 1,
                 expected_sha256: str | None = None, providers: list | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        path = Path(model_path or os.environ.get("EYEAUTH_MODEL") or (PLAIN_FILE if PLAIN_FILE.exists() else MODEL_FILE))
        if not path.exists():
            raise FileNotFoundError(f"no model at {path}; model weights are not distributed, see models/README.md")
        raw = path.read_bytes()
        model = decrypt_model(path, key) if raw.startswith(MAGIC) else raw
        del raw
        _check_integrity(model, expected_sha256)  # checked on the plain ONNX bytes, encrypted or not
        self.session = ort.InferenceSession(model, so, providers=providers or default_providers())
        del model

    def embed(self, image_bgr: np.ndarray, eyes) -> np.ndarray:
        """Unit 512-d vector. eyes = ((left_x, left_y), (right_x, right_y)) in image pixels.
        The band and its mirror image are both embedded and averaged (as in all reported results)."""
        x = _to_input(eye_band(image_bgr, eyes[0], eyes[1]))
        batch = np.ascontiguousarray(np.stack([x, x[:, :, ::-1]]))
        out = self.session.run(["embedding"], {"input": batch})[0]
        return _unit(_unit(out[0]) + _unit(out[1]))

    @staticmethod
    def compare(a: np.ndarray, b: np.ndarray, threshold: float = THRESHOLD_STRICT) -> dict:
        cos = float(np.dot(_unit(a), _unit(b)))
        score = 100.0 / (1.0 + math.exp(-(_SCORE_W * cos + _SCORE_B)))
        return {"cosine": round(cos, 4), "score": round(score, 1), "match": cos >= threshold}

    def verify(self, img_a, eyes_a, img_b, eyes_b, threshold: float = THRESHOLD_STRICT) -> dict:
        return self.compare(self.embed(img_a, eyes_a), self.embed(img_b, eyes_b), threshold)


def _eyes_arg(text: str):
    lx, ly, rx, ry = map(float, text.split(","))
    return (lx, ly), (rx, ry)


def _main(argv):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m eyeauth.inference", description="EyeAuth eye-region identity check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="compare two photos")
    c.add_argument("image_a")
    c.add_argument("image_b")
    c.add_argument("--eyes", action="append", type=_eyes_arg, required=True,
                   help="lx,ly,rx,ry eye centres; give once per image, in order")
    e = sub.add_parser("encrypt", help="encrypt an ONNX model with a new random key")
    e.add_argument("src")
    e.add_argument("dst")
    args = ap.parse_args(argv)

    if args.cmd == "encrypt":
        key = encrypt_model(args.src, args.dst)
        print(f"encrypted -> {args.dst}\nkey (store it safely, it is not saved anywhere): {key}")
        return
    if len(args.eyes) != 2:
        sys.exit("give --eyes twice, one per image")
    imgs = [cv2.imread(p) for p in (args.image_a, args.image_b)]
    if any(i is None for i in imgs):
        sys.exit("could not read an image")
    print(EyeBand().verify(imgs[0], args.eyes[0], imgs[1], args.eyes[1]))


if __name__ == "__main__":
    _main(sys.argv[1:])
