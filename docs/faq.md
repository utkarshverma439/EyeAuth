---
title: Frequently asked questions
description: Answers about Auvora EyeAuth, an open-source eye-region biometric authentication framework - how it works, accuracy, liveness, privacy, licensing, scale and installation.
---

# Frequently asked questions

Every answer below is based on the project's own documentation: the
[README](https://github.com/utkarshverma439/EyeAuth#readme), [Architecture](ARCHITECTURE.md),
[Authentication guide](authentication.md), [Model card](model-card.md), [Training guide](training.md),
[Results](results/results.md) and
[THIRD_PARTY_NOTICES.md](https://github.com/utkarshverma439/EyeAuth/blob/main/THIRD_PARTY_NOTICES.md).

## General

### What is Auvora EyeAuth?

Auvora EyeAuth is an open-source biometric authentication framework, written in Python, that recognises people
from the **eye region** (periocular recognition). Because it only uses the band around the eyes, it keeps working
when a mask, scarf or hand covers the lower face. It was designed, built and trained by Utkarsh Verma.

### What does the project include?

- The complete sign-in pipeline: face detection, photo-quality checks, passive liveness, eye-band alignment, the
  eye-band embedding network, matching and the decision with lockouts.
- Accounts with up to 3 registered "looks" (for example natural, glasses, mask), password sign-in, sessions and
  an encrypted template store with an audit log.
- A local webcam web app, a command line (`python -m eyeauth.auth`) and a Python API (`EyeAuthPipeline`).
- The training, evaluation and threshold-calibration pipeline used to build the eye-band model.

### What is it not?

It is a **research prototype**. Version 1.0.0 means a stable public API, not a production certification: it has
not had an independent security review, it does not claim to stop every presentation attack (see
[liveness](#liveness-and-anti-spoofing)), and trained model weights are not distributed.

### Who is it for?

Developers and researchers who want to study, reproduce or build on eye-region (periocular) authentication, for
example as a fallback after a full-face check, or for situations where the lower face is covered.

## How it works

### How does EyeAuth recognise someone?

For each camera frame:

1. The SCRFD detector (`det_10g`, from InsightFace) finds the face and five landmarks.
2. Photo-quality checks refuse frames with more than one person, low confidence, wrong distance, too few pixels
   between the eyes or a strong head turn. These frames are skipped, not counted as failures.
3. Two MiniFASNet anti-spoofing networks estimate whether the face is real.
4. A similarity transform moves the two eye centres to fixed points in a 112 × 112 image; everything outside
   rows 30-74 is painted grey, so forehead, nose, mouth and chin cannot influence the result.
5. The eye-band network (IR-50 plus a residual adapter, about 44.6 million parameters) turns the band into a
   512-number unit vector. Each frame is embedded as-is and mirrored, and the two are averaged.

Once enough good frames are collected, EyeAuth checks that every frame shows the same person, averages the
vectors, compares the result with the stored looks by cosine similarity and applies a calibrated threshold,
margin and lockout rules.

### How was the eye-band network trained?

By **knowledge distillation**. A full-face AdaFace IR-50 model acts as the teacher; the student sees only the eye
band and is trained to point in the same direction as the teacher (loss `1 − cosine`), plus `0.1 ×` an ArcFace
margin loss (scale 32, margin 0.4) where identity labels exist. Training used 43,617 CelebA photos of 2,221
people plus 2,233 unlabelled photos, with webcam-style augmentation, in two stages (adapter only, then the
adapter, last IR stage and output layer). Validation and test people were kept separate. Details:
[Training guide](training.md) and [Model card](model-card.md).

### How is this different from full-face recognition?

- **Input:** only the eye band (rows 30-74 of an aligned 112 × 112 crop) is used; the rest of the face is
  masked out, so masks, scarves and hands over the lower face make no difference to the input.
- **Alignment:** it aligns on two points (the eye centres) instead of five, because nose and mouth landmarks are
  unreliable under a mask.
- **Accuracy trade-off:** less of the face means less information. On the CelebA test set the eye-band model
  reaches 4.75% EER, against 3.25% for the full-face teacher it was distilled from.
- The model card describes the intended use as a fallback after a full-face check, for one claimed identity.

### What is a "look"?

A registered appearance of the same person, for example *Natural*, *Glasses* or *Mask / covered*. Each account
can have up to 3. A new look must match the account's existing looks and must not match another account.

## Accuracy

### How accurate is it?

For the internally trained `eyeband_ir50_v0.1` model, on people never seen in training, with the threshold fixed
on validation people:

| Model | Input | LFW, 10-fold | CelebA test accuracy | CelebA test EER |
|---|---|---|---|---|
| full-face reference (teacher) | full face | 99.82% | 97.85% | 3.25% |
| **EyeAuth (`eyeband_ir50_v0.1`)** | eye band | **99.22%** | **96.07%** | **4.75%** |
| network before eye-band training | eye band | 99.17% | 95.90% | 5.08% |

The CelebA test set has 1,000 identities, 20,000 genuine and 100,000 impostor pairs.

### What are the caveats on those numbers?

- **LFW is optimistic.** It is an easy celebrity benchmark that probably overlaps the starting network's
  training identities, so treat it as an upper bound. CelebA test is the realistic figure.
- **Not yet measured:** webcam capture, real masks, spoof attacks, and accuracy per demographic group.
- Sunglasses, closed eyes, strong head turns, heavy eye make-up and very small faces lower accuracy.
- The numbers describe a model that is **not distributed**; a model you train yourself must be evaluated again.

### What are the security levels?

Thresholds are calibrated for the exact decision rule on 773 people never used for training or calibration
(596,756 impostor trials), worst case of three looks and one effective frame:

| Level | Match threshold | Liveness | Wrong person accepted | Right person rejected |
|---|---|---|---|---|
| standard | 0.3522 | 0.50 | 0.106% | 3.6% |
| **high** (default) | **0.4366** | **0.60** | **0.009%** | 5.0% |
| maximum | 0.5085 | 0.70 | ≈0.0005% (3 observed) | 8.3% |

Rates are per attempt. Five failures within 15 minutes lock the account for 30 minutes.

### How fast is it?

Measured on an Apple silicon Mac with 640 × 480 frames: detection 20 ms and the eye-band network 12 ms with
Core ML, liveness 6 ms, about 40-50 ms per frame on the server, and a median Face ID sign-in of 196 ms from start
to signed in (8 runs, press photos sent through the HTTP API, not a live webcam). On the CPU the eye-band network
takes 363 ms.

## Liveness and anti-spoofing

### Does EyeAuth detect photos and screens?

EyeAuth runs **passive liveness** on every frame: two MiniFASNet models (MiniFASNetV2 and MiniFASNetV1SE)
look at the face at 2.7× and 4× crop scales and their "real" probabilities are averaged. The decision is taken
over a sliding window: enough frames must pass, at least 60% of them must pass, and their average must reach the
level's liveness threshold (0.60 at *high*). Frames that fail liveness are never used for matching. Without the
liveness model files, the pipeline refuses to start (fail-closed).

### What attacks are not covered?

No defence is claimed against high-quality replayed video or 3D masks, and virtual-camera blocking is best effort
only. The liveness models were not evaluated on spoof attacks as part of this project. For sensitive data, use
EyeAuth as one factor alongside a password or a hardware key.

### Is there active (challenge-response) liveness?

Yes. On top of passive liveness, version 1.0.0 has:

- **an adaptive head-turn challenge:** the server picks a random direction and you turn your head that way and
  back. It is asked at every Face ID registration, at the `maximum` level (two turns, in opposite directions) and
  whenever passive liveness is within 0.20 of the threshold;
- **frozen-frame detection:** 3 byte-identical face crops in a row (64 × 64 grey fingerprints) fail the capture
  as a suspected replay or injected still image;
- **best-effort blocking of known virtual cameras,** based on the camera label the browser reports;
- **a same-person check:** every frame of a capture must show the same person.

These narrow, but do not remove, the gaps above.

## Privacy and security

### Are photos stored?

No. Frames live in memory only during a capture and are never written anywhere. The audit log records time,
account, action, result and reason, never images or vectors.

### How are biometric templates protected?

Each look's vectors are encrypted with AES-256-GCM using the store key, with the account and look names bound
into the encryption, so a record copied to another account cannot be decrypted. Passwords use scrypt; session
tokens are stored only as SHA-256 hashes. The model file can be stored encrypted and is checked against a
SHA-256 hash (`EYEAUTH_MODEL_SHA256`).

### Does it send data to a server?

No. By default the web app listens on 127.0.0.1 only, refuses foreign Host headers and cross-origin requests,
never logs request bodies or frames, and uses no external scripts or fonts. The training pipeline downloads
third-party models and datasets when you run it.

### What legal obligations apply?

Eye images and vectors identify people. Use EyeAuth only with informed consent and a lawful basis (for example
GDPR Art. 9, BIPA, India's DPDP Act), store vectors encrypted and let people delete their data. This is not legal
advice.

### How do I report a vulnerability?

Privately, through GitHub's private vulnerability reporting on the repository's Security tab. See
[SECURITY.md](https://github.com/utkarshverma439/EyeAuth/blob/main/SECURITY.md).

## Licensing and commercial use

### What is the licence?

The **source code and documentation** are licensed under the **Apache License 2.0**, Copyright 2026 Utkarsh
Verma. Third-party code keeps its own licence (for example, the IR-50 definition adapted from AdaFace/CVLFace is
MIT, Copyright (c) 2022 Minchul Kim).

### Are model weights included?

No. **No model weights are distributed** with the repository. The trained eye-band weights are derived from
AdaFace WebFace4M weights (non-commercial research terms) and trained on CelebA (non-commercial; derived data may
not be exploited commercially or redistributed), with crops from InsightFace detections. They are **not**
Apache-licensed. Encrypting them does not change that. The MiniFASNet liveness models are Apache-2.0 upstream
but are also not shipped; get them from the upstream repository.

### Can I use EyeAuth commercially?

The Apache-2.0 **code** can be used commercially under its terms. A **trained model** produced with the default
recipe cannot, because of the upstream non-commercial terms. The runtime also uses InsightFace's detector model,
which is for non-commercial research only unless you obtain a commercial licence. A commercially usable system
needs a full retrain in which every input has commercial rights: starting weights with a commercial licence (or
trained from scratch), face images you hold rights and consent for, and a landmark detector with a commercial
licence. The code supports that retrain; only the inputs must change. See
[models/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/models/README.md).

## Scale and deployment

### How many users does Face ID support?

**Face ID without a user name (1:N)** compares the face with every account, so each extra account is another
chance of a wrong match. The threshold rises with the number of accounts: 0.52 up to 10, 0.60 up to 50 and 0.63
up to 100. It is **calibrated up to 100 accounts** and switches off above that; people then sign in with their
password. The best account must also beat the runner-up by 0.05. Ten failed Face ID attempts from anyone within
15 minutes pause Face ID for 15 minutes.

### What should I use with more users?

**1:1 verification with a user name** (`EyeAuthPipeline.verify` or `python -m eyeauth.auth verify`). It compares
with one account only and uses the level threshold (0.4366 at *high*), so it is the recommended choice when many
people are registered.

### Can I deploy it as a multi-user service?

Yes. By default EyeAuth is a local, single-machine app (FastAPI under uvicorn on 127.0.0.1, SQLite store,
in-memory capture state). For a multi-user service, install the `server` extra or use the Docker stack in
[deploy/](https://github.com/utkarshverma439/EyeAuth/blob/main/deploy/README.md): Caddy (HTTPS, load balancing),
several app workers, PostgreSQL 19 and Valkey 9 (Redis-compatible) for capture state and rate limits, with
`/healthz`, `/readyz` and `/metrics` endpoints. Even then, EyeAuth remains a research prototype without
independent security testing.

## Installation, running and training

### What do I need?

Python 3.10 or newer. Core dependencies are NumPy, OpenCV (headless) and ONNX Runtime. Extras:

- `auth`: `cryptography`, `insightface`, `fastapi` and `uvicorn`, enough to run the local web app;
- `server`: `auth` plus `redis`, `psycopg` and `prometheus-client` for PostgreSQL, Valkey/Redis and metrics;
- `train`: PyTorch and the training tools;
- `dev`: pytest and the test dependencies.

You also need model files you are entitled to use.

### How do I install and run the web app?

```bash
git clone https://github.com/utkarshverma439/EyeAuth.git && cd EyeAuth
python -m venv .venv && source .venv/bin/activate
pip install -e ".[auth]"
python -m eyeauth.auth init              # creates the template-store key
python -m eyeauth.auth.web               # open http://127.0.0.1:8765
```

Place `models/eyeband_ir50_v0.1.onnx` (or the encrypted `.onnx.enc` with its key) and the two MiniFASNet files in
`models/liveness/` first. Then create an account, open **Profile → Face ID → Set up Face ID**, sign out and click
**Face ID**.

### How do I use it from Python?

```python
import cv2
from eyeauth.auth import EyeAuthPipeline

with EyeAuthPipeline() as auth:
    auth.register("alice", "Natural", [cv2.imread(p) for p in ["a1.jpg", "a2.jpg", "a3.jpg"]])
    print(auth.identify([cv2.imread("masked.jpg")] * 3))         # Face ID without a user name
    print(auth.verify("alice", [cv2.imread("masked.jpg")] * 3))  # with a user name
```

### How do I train my own model?

```bash
pip install -e ".[train,dev]"
python -m eyeauth.data.download                       # you accept each dataset's and model's terms
python -m eyeauth.data.prep celeba && python -m eyeauth.data.prep lfw
python -m eyeauth.teacher_cache --teacher adaface
python -m eyeauth.train --name ada_s1 --backbone adaface --teacher adaface --stage 1 --epochs 4
python -m eyeauth.train --name ada_s2 --backbone adaface --teacher adaface --stage 2 --init ada_s1 --epochs 3 --lr 2e-4 --backbone-lr 1e-5
python -m eyeauth.evaluate --model run:ada_s2 --model raw-eyes:adaface --model teacher:adaface
python -m eyeauth.export_onnx --run ada_s2 --out models/eyeband_ir50_v0.1.onnx
```

After any model change, re-calibrate the thresholds with `scripts/calibrate_policy.py` and
`scripts/calibrate_identification.py`. See the [Training guide](training.md).

### How do I run the tests?

```bash
pip install -e ".[dev]"
pip install torch            # tests/test_core.py imports the training data code
python -m pytest
```

There are 71 tests. The 4 PostgreSQL and Redis backend tests are skipped unless `EYEAUTH_TEST_PG_URL` and
`EYEAUTH_TEST_REDIS_URL` are set. Tests use generated arrays and tiny generated ONNX models, never real biometric
data.

### How do I cite EyeAuth?

Use the repository's
[CITATION.cff](https://github.com/utkarshverma439/EyeAuth/blob/main/CITATION.cff) (GitHub shows a
"Cite this repository" button for it).
