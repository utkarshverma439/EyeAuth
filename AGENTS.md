# AGENTS.md: guidance for AI coding agents

This file tells AI coding agents (and humans) how to work safely in the Auvora EyeAuth repository. Read
[CONTRIBUTING.md](CONTRIBUTING.md) too; its ground rules apply to agents as well.

## What this project is

Auvora EyeAuth is an Apache-2.0 Python framework for biometric authentication from the eye region (works with
masks). It is a research prototype: not production-certified and not independently security-tested. Trained model
weights are **not** distributed and are **not** Apache-licensed. Never write docs or code comments that claim
otherwise, and never invent accuracy, speed or security numbers: every figure must come from a reproducible run
documented in `docs/results/`.

## Repository layout

```
eyeauth/
  inference.py          runtime: eye-band preprocessing, ONNX/Core ML, model encryption, SHA-256 integrity, CLI
  geometry.py           training-side alignment and eye-band geometry (must match inference.py pixel for pixel)
  auth/                 sign-in system
    pipeline.py           decisions: register, add look, verify (1:1), identify (1:N), lockout, audit
    capture.py            streaming capture sessions, sliding-window liveness; memory or Valkey/Redis state
    antispoof.py          head-turn challenge, frozen-frame detection, virtual-camera blocking
    liveness.py           MiniFASNet passive liveness (fail-closed without models)
    locator.py            SCRFD face detection and photo-quality checks
    accounts.py           sign up, passwords (scrypt), sessions
    store.py              AES-256-GCM encrypted store on SQLite or PostgreSQL
    config.py, reasons.py security levels and calibrated thresholds; reason codes and messages
    web/                  FastAPI app (app.py, run by __main__.py with uvicorn) + static/ HTML, CSS, JS, assets
    __main__.py           command line (python -m eyeauth.auth)
  models/               IR-50 backbone and residual adapter (PyTorch)
  data/                 downloads, detection/alignment cache, augmentation, datasets
  detection.py          InsightFace SCRFD detector helpers; paths.py: data, cache and model locations (env vars)
  train.py, evaluate.py, metrics.py, export_onnx.py, teacher_cache.py, embed.py
scripts/                threshold calibration (calibrate_policy.py, calibrate_identification.py), run_all.sh,
                        build_llms_full.py
tests/                  pytest suite (generated arrays and tiny generated ONNX models only)
docs/                   MkDocs site sources: architecture, authentication, model card, training, FAQ, results
models/                 README.md and manifest.json only; everything else is git-ignored
```

## Setting up and running tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install torch            # tests/test_core.py imports the training data code
python -m pytest             # must pass before you finish (4 backend tests skip without PostgreSQL/Valkey)
```

Backend tests run when `EYEAUTH_TEST_PG_URL` and `EYEAUTH_TEST_REDIS_URL` point at disposable servers. Lint with
`ruff check .` (ruff 0.17.6, as in CI; configuration in `ruff.toml`). Do not mass-reformat files you are not otherwise
changing; keep diffs focused.

## Running the web app

```bash
pip install -e ".[auth]"
python -m eyeauth.auth init          # creates .cache/keys/store.key
python -m eyeauth.auth.web           # http://127.0.0.1:8765
```

It needs model files that are not in the repository (see [models/README.md](models/README.md)). If they are
missing, do not download, generate or commit substitutes; tests use generated models instead.

## Documentation

- Docs site: `pip install -r docs/requirements.txt && mkdocs serve`.
- After changing `README.md` or anything in `docs/`, regenerate the LLM bundle:
  `python3 scripts/build_llms_full.py` (CI-style check: `--check`).
- Keep `llms.txt`, `CITATION.cff`, `codemeta.json` and `CHANGELOG.md` consistent with any version or feature
  change.

## Hard rules

1. **Never commit model weights, keys, photos or biometric data.** No `.onnx`, `.enc`, `.pt`, `.pth`,
   `.safetensors`, `.npz`/`.npy` embeddings, `.key`/`.pem` files, `.env` files, face or eye images, datasets or
   database files (`.cache/` is git-ignored; keep it that way). Brand images under `docs/` and
   `eyeauth/auth/web/static/` are the only allowed images. Do not paste biometric data into issues, logs or tests.
2. **Keep preprocessing identical.** `eyeauth/geometry.py` (training) and `eyeauth/inference.py` (runtime) must
   produce the same pixels for the eye band. Change both together; `tests/test_inference.py` checks this.
3. **Re-calibrate after model or preprocessing changes.** Thresholds in `eyeauth/auth/config.py` are measured, not
   chosen. After any change to the model, the preprocessing or the decision rule, re-run `eyeauth.evaluate`,
   `scripts/calibrate_policy.py` and `scripts/calibrate_identification.py`, and update `docs/results/` and the
   docs that quote the numbers.
4. **Licence headers on new files.** New source files start with the Apache 2.0 header used in existing files
   (`# Copyright 2026 Utkarsh Verma` followed by the standard notice). If you adapt third-party code, keep its
   notice and add it to `THIRD_PARTY_NOTICES.md` and `NOTICE`; do not copy code with incompatible licences.
5. **Security-sensitive code stays fail-closed.** Do not weaken liveness, lockouts, Host/Origin checks, size caps,
   encryption, the SHA-256 model check or the 1:N account limit to make a test pass. Never log or store frames,
   passwords or keys, never log vectors, and never return a score or account name for a failed Face ID attempt.
6. **No unsupported claims.** Do not describe EyeAuth as production-ready, certified, or safe against all spoofs,
   and keep the non-commercial status of trained weights explicit.
7. **Do not commit, push, tag or publish** unless the maintainer asks you to.

## Pull requests

Follow [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md): tests pass, no weights/keys/photos,
licence headers present, claims backed by a reproducible run. Report security issues privately
([SECURITY.md](SECURITY.md)).
