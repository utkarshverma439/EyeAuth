# Changelog

All notable changes to Auvora EyeAuth are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Model weights are never part of a release (see
[models/README.md](models/README.md)).

## [1.0.0] - Unreleased

Initial public release of the source code (Apache 2.0). No model weights are attached. Version 1.0.0 marks a
stable public API; it is **not** a production certification. EyeAuth has not been independently security-tested,
and trained weights inherit non-commercial upstream terms.

Release notes: [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md).

### Added

**Model training and evaluation**

- Eye-band distillation training: frozen face backbone with a residual adapter, cosine distillation from the
  full-face teacher, optional ArcFace margin, two-stage schedule with partial unfreezing.
- Backbone loaders for AdaFace IR-50 and EdgeFace-Base, plus an ImageNet ResNet-50 baseline.
- Data pipeline: InsightFace detection and alignment cache, two-point eye-only alignment, webcam-style
  augmentation, person-disjoint CelebA splits and the official LFW pairs protocol.
- Evaluation: EER, FAR/FRR at a validation-chosen threshold, strict threshold at FAR ≤ 0.1%, TAR@FAR and 0-100
  score calibration.
- ONNX export with a parity check.

**Runtime**

- `eyeauth.inference`: ONNX embedding, mirror averaging, cosine comparison, a CLI, optional AES-256-GCM encrypted
  model files decrypted in memory, and a SHA-256 integrity check.

**Authentication pipeline (`eyeauth.auth`)**

- Accounts with passwords (scrypt) and up to 3 face variants ("looks").
- Multi-frame 1:1 login with a same-person check, and Face ID without a user name (1:N, calibrated up to 100
  accounts).
- Passive liveness (MiniFASNet) on every frame.
- Security levels calibrated for the decision rule (high: 0.009% false accepts on unseen people).
- Single-use step-up tokens before face changes, and lockout.
- AES-256-GCM encrypted templates (SQLite locally, PostgreSQL on a server), with in-place migration of v1 SQLite
  databases.
- Audit log, CLI and a local webcam web app (FastAPI).

**Anti-spoofing**

- Adaptive active anti-spoofing: a random head-turn challenge is requested when passive liveness is borderline.
  It is always required at registration and at the `maximum` security level.
- Detection of frozen or injected still frames.
- Best-effort blocking of known virtual cameras. This does not stop every injected stream.

**Production server option**

- FastAPI served by uvicorn workers, PostgreSQL storage, and Valkey/Redis for encrypted capture state and shared rate limits.
- A non-root Docker image and a Docker Compose stack with a Caddy HTTPS reverse proxy.
- Health and monitoring endpoints: `/healthz`, `/readyz` and `/metrics`.
- SQLite and in-memory state remain the defaults for local use.

**Project**

- Tests for geometry, metrics, splits, augmentation, encryption round-trip, integrity check, accounts, the web app,
  and end-to-end with a generated ONNX model. PostgreSQL and Valkey/Redis backend tests run when
  `EYEAUTH_TEST_PG_URL` / `EYEAUTH_TEST_REDIS_URL` are set.
- Project metadata and documentation: `CITATION.cff`, `codemeta.json`, `llms.txt` / `llms-full.txt`, a MkDocs
  documentation site, an FAQ and this changelog.
- Repository automation: CI (ruff, tests against PostgreSQL and Valkey, Docker build), documentation deployment to
  GitHub Pages, release workflow (PyPI trusted publishing, GitHub release, container image on GHCR), CodeQL,
  OpenSSF Scorecard, Dependabot and pre-commit hooks.

### Known limitations

- No claimed defence against high-quality replayed video or 3D masks.
- Not independently security-tested; not production-certified.
- Not evaluated on webcams, real masks, spoof attacks or demographic groups.
- Trained model weights are not distributed and are not Apache-licensed.

[1.0.0]: https://github.com/utkarshverma439/EyeAuth/releases/tag/v1.0.0
