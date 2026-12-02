---
title: Auvora EyeAuth
description: Open-source eye-region biometric authentication that works with masks. Passive liveness, calibrated thresholds, encrypted templates, local web app, CLI, Python API and training pipeline.
---

# Auvora EyeAuth

**See. Verify. Secure.**

Auvora EyeAuth is an open-source biometric authentication framework that recognises people from the
**eye region**, so it keeps working when a mask, scarf or hand covers the lower face. It is designed, built and
trained by Utkarsh Verma.

!!! warning "Research prototype"
    The source code is Apache-2.0. **Trained model weights are not distributed** and are not Apache-licensed:
    they inherit non-commercial terms from AdaFace/WebFace4M, CelebA and InsightFace's models. EyeAuth has not
    been independently security-tested and is not production-certified. See the
    [FAQ](faq.md#licensing-and-commercial-use) and
    [THIRD_PARTY_NOTICES.md](https://github.com/utkarshverma439/EyeAuth/blob/main/THIRD_PARTY_NOTICES.md).

| Secure authentication | Eye and face verification | Liveness detection | Privacy first |
|---|---|---|---|
| calibrated thresholds, lockout, signed-in sessions | face found and checked, eye region matched | passive liveness on every frame, adaptive head-turn challenge, replay and virtual-camera checks | runs locally, encrypted templates, photos never stored |

## What it does

- **Sign up** with a user name and password.
- **Face ID set-up:** register up to **3 looks** (for example natural, glasses, mask). The camera captures
  automatically and guides you live.
- **Sign in with Face ID** without a user name, or with a password.
- **Protection:** passive liveness on every frame, an adaptive head-turn challenge, replay and virtual-camera
  checks, a same-person check across frames, thresholds calibrated on unseen people, lockouts and AES-256-GCM
  encrypted storage.

Version 1.0.0 ships every step from detection to decision, the training and evaluation pipeline, calibration
scripts, a local web app, a command line and a Python API.

## How it works

```mermaid
flowchart LR
    F["Camera frame"] --> D["Face + 5 landmarks<br/>(SCRFD)"]
    D --> Q["Quality checks"]
    Q --> L["Passive liveness<br/>(MiniFASNet x2)"]
    L --> A["Align on both eyes<br/>keep rows 30-74 of 112x112"]
    A --> N["Eye-band network<br/>IR-50 + adapter, 512-d"]
    N --> M["Cosine match vs. stored looks<br/>calibrated threshold, lockout"]
```

Read the full walk-through in the [Architecture](ARCHITECTURE.md) page and the
[Authentication guide](authentication.md).

## Accuracy at a glance

Measured on people never seen in training. The threshold was fixed on validation people.

| Model | Input | LFW, 10-fold | CelebA test accuracy | CelebA test EER |
|---|---|---|---|---|
| full-face reference (teacher) | full face | 99.82% | 97.85% | 3.25% |
| **Auvora EyeAuth (`eyeband_ir50_v0.1`)** | eye band | **99.22%** | **96.07%** | **4.75%** |

LFW is an optimistic upper bound; CelebA test is the realistic figure. Not yet measured: webcam capture, real
masks, spoof attacks and accuracy per demographic group. Details: [Results](results/results.md) and
[Model card](model-card.md).

## Quick start

```bash
git clone https://github.com/utkarshverma439/EyeAuth.git && cd EyeAuth
python -m venv .venv && source .venv/bin/activate
pip install -e ".[auth]"
# put model files you are entitled to use in models/ (see Models, below)
python -m eyeauth.auth init
python -m eyeauth.auth.web               # open http://127.0.0.1:8765
```

## Version 1.0.0

Version 1.0.0 is the initial public release (see the
[changelog](https://github.com/utkarshverma439/EyeAuth/blob/main/CHANGELOG.md) and
[release notes](releases/v1.0.0.md)). It means the public API, HTTP endpoints, configuration and storage schema
are stable; it is not a security certification. It includes:

- adaptive active anti-spoofing: a random head-turn challenge at every Face ID registration, at the `maximum`
  level (two opposite turns) and when passive liveness is borderline;
- detection of frozen or injected still frames, and best-effort blocking of known virtual cameras;
- a production server option: FastAPI app workers behind Caddy (HTTPS), PostgreSQL 19, Valkey 9
  (Redis-compatible), Docker images and Docker Compose, plus `/healthz`, `/readyz` and `/metrics`
  ([deployment guide](https://github.com/utkarshverma439/EyeAuth/blob/main/deploy/README.md)). SQLite and
  in-memory state remain for local use.

## Learn more

- [FAQ](faq.md): accuracy, liveness, privacy, licensing, scale
- [Training and evaluation](training.md)
- [README on GitHub](https://github.com/utkarshverma439/EyeAuth#readme)
- [Models: why no weights are distributed](https://github.com/utkarshverma439/EyeAuth/blob/main/models/README.md)
- [Security policy](https://github.com/utkarshverma439/EyeAuth/blob/main/SECURITY.md)
