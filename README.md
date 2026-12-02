<div align="center">

<!-- <img src="docs/assets/auvora-banner.jpg" alt="Auvora EyeAuth: See. Verify. Secure." width="360"> -->

# Auvora EyeAuth

**See. Verify. Secure.** 

An open-source biometric authentication framework that recognises people from the
**eye region**, so it keeps working when a mask, scarf or hand covers the lower face.

Designed, built and trained by **Utkarsh Verma**.

[![CI](https://github.com/utkarshverma439/EyeAuth/actions/workflows/ci.yml/badge.svg)](https://github.com/utkarshverma439/EyeAuth/actions/workflows/ci.yml)
[![Code licence: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue.svg)](LICENSE)
[![Model weights: not distributed](https://img.shields.io/badge/model%20weights-not%20distributed-lightgrey.svg)](models/README.md)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-informational.svg)
![Model: research only](https://img.shields.io/badge/model-research%20only-orange.svg)

| Secure Authentication | Eye & Face Verification | Liveness Detection | Privacy First |
|---|---|---|---|
| calibrated thresholds, lockout, signed-in sessions | face found and checked, eye region matched | passive liveness on every frame, adaptive head-turn challenge, replay and virtual-camera checks | runs locally, encrypted templates, photos never stored |

</div>

---

## Contents

1. [What it does](#what-it-does)
2. [Screens](#screens)
3. [Quick start](#quick-start)
4. [How it works, step by step](#how-it-works-step-by-step)
5. [Accuracy](#accuracy)
6. [Speed](#speed)
7. [Using it from code and the command line](#using-it-from-code-and-the-command-line)
8. [Training and evaluating a model](#training-and-evaluating-a-model)
9. [Repository layout](#repository-layout)
10. [Security, privacy and limitations](#security-privacy-and-limitations)
11. [Licence](#licence)
12. [Notes on pretrained components](#notes-on-pretrained-components)
13. [References: where the ideas come from](#references-where-the-ideas-come-from)
14. [Acknowledgments](#acknowledgments)

---

## What it does

Auvora EyeAuth is a complete sign-in system built around one idea: **the region around the eyes is distinctive
enough to identify a person, and it stays visible when the rest of the face is covered.**

| | |
|---|---|
| **Sign up** | user name and password; you are signed in straight away |
| **Face ID set-up** | under *Profile*, register up to **3 looks** (for example natural, glasses, mask). The camera captures **automatically**: it guides you live and saves the look when it has enough good frames |
| **Sign in with Face ID** | click *Face ID*, look at the camera; Auvora recognises you in about a quarter of a second of analysis, without a user name |
| **Sign in with a password** | always available as an alternative |
| **Protection** | passive liveness on every frame, an adaptive head-turn challenge, replay and virtual-camera detection, a same-person check across frames, thresholds calibrated on unseen people, lockouts, encrypted storage |

**Implemented:**
- every step from detection to decision;
- the training and evaluation pipeline;
- calibration scripts;
- anti-spoofing in layers: passive liveness, an adaptive head-turn challenge, frozen-frame (replay) detection and
  virtual-camera blocking;
- a production server: FastAPI workers, PostgreSQL, Valkey/Redis, an HTTPS proxy, Docker images, health checks
  and Prometheus metrics ([deploy/](deploy/README.md));
- a web app, a command line and a Python API.

**Not included:**
- a commercially licensed model (the reference model is research-only; train your own for products);
- defences against 3D masks and high-quality replayed video, and independent presentation-attack testing
  (ISO/IEC 30107-3);
- Face ID without a user name above 100 accounts.

**Version 1.0.0** means the public API, HTTP endpoints, configuration and storage schema are stable and follow
semantic versioning. It is not a security certification: see [Security, privacy and limitations](#security-privacy-and-limitations).

## Screens

| Sign in | Face ID capture | Profile |
|---|---|---|
| <img src="docs/assets/screens/sign-in.png" alt="Sign-in screen with the 3D Auvora emblem and sign-in card" width="380"> | <img src="docs/assets/screens/face-id.png" alt="Face ID capture window with tick ring and progress steps" width="240"> | <img src="docs/assets/screens/profile.png" alt="Profile page with Face ID looks and password settings" width="380"> |

The Face ID image shows the window's design; in use, the circle shows the live camera.

Full system architecture, flow charts and data model: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Quick start

```bash
git clone https://github.com/utkarshverma439/EyeAuth.git && cd EyeAuth
```

Put the model files in place. They are not in the repository; see [models/README.md](models/README.md):
- `models/eyeband_ir50_v0.1.onnx`, or the encrypted `.onnx.enc` with its key in `.cache/keys/model.key`;
- `models/liveness/2.7_80x80_MiniFASNetV2.onnx` and `models/liveness/4_0_0_80x80_MiniFASNetV1SE.onnx`.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[auth]"                 # adds cryptography, insightface, FastAPI and uvicorn to the core runtime
python -m eyeauth.auth init              # creates the template-store key (.cache/keys/store.key)
python -m eyeauth.auth.web               # open http://127.0.0.1:8765
```

All setup commands (local, development, Docker production, free Oracle Cloud hosting) are in [SETUP.md](SETUP.md).

1. Create an account.
2. Open **Profile → Face ID → Set up Face ID** and look at the camera.
3. Sign out, then click **Face ID**.

### Production deployment

For a multi-user service, use the Docker stack in [deploy/](deploy/README.md): Caddy 2.11 (automatic HTTPS),
several FastAPI app workers on Python 3.12, PostgreSQL 19 and Valkey 9.

```bash
git clone -b production https://github.com/utkarshverma439/EyeAuth.git && cd EyeAuth
cp deploy/.env.example deploy/.env       # fill in the domain, keys and passwords
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build --scale app=3
```

**Branches:**

| Branch | Use it for |
|---|---|
| `production` | deployments: only released, tested code (currently 1.0.0) |
| `main` | development: new features and dependency updates land here first, then move to `production` in a release |

**Free hosting:** [deploy/oracle/](deploy/oracle/README.md) sets up the same stack on an Oracle Cloud Always Free
ARM VM with one script (`sudo bash setup.sh --domain your.domain`). GitHub Pages can host only the docs site, not
the app.

Read the [production checklist](deploy/README.md#production-checklist) before going live.

---

## How it works, step by step

### 1. The big picture

```
 Browser (camera)                         Auvora server (127.0.0.1)                      Storage (local)
 ────────────────                         ─────────────────────────                     ───────────────
 640 px JPEG frames  ──► capture session ──► per frame:                                  SQLite database
 streamed one by one      (in memory)        ① find the face and 5 landmarks             · accounts (scrypt hashes)
                                             ② photo-quality checks                      · face looks (AES-256-GCM)
 live hints, progress  ◄──────────────────   ③ liveness: real face or photo/screen?      · sessions (token hashes)
 tick ring                                   ④ cut and align the eye band                · lockouts, audit log
                                             ⑤ eye-band network → 512-number vector
                                           once enough good frames:
 signed in / saved     ◄── decision ◄──    ⑥ same person in every frame?
                                             ⑦ compare with stored looks (cosine)
                                             ⑧ threshold, margin, lockout → decision
```

Every step is described below in the order a frame goes through it.

### 2. Finding the face (step ①)

- Each frame goes to the **SCRFD** face detector (`det_10g`, from InsightFace).
- The detector returns a box around each face and **five landmarks**: both eye centres, the nose tip and both
  mouth corners.
- Only the two eye centres are needed later. The other landmarks are used for quality checks, and are unreliable
  when a mask covers them.

Code: [`eyeauth/auth/locator.py`](eyeauth/auth/locator.py).

### 3. Photo-quality checks (step ②)

A frame is skipped, with a live hint to the user, if:

| Check | Rule | Hint shown |
|---|---|---|
| exactly one person | a second face at least 30% the size of the main one is refused | "Only you in view, please" |
| detector confidence | ≥ 0.5 (masks lower it, so the bar is not higher) | "More light on your face" |
| distance | face width 10-60% of the frame | "Move a little closer" / "Move back a little" |
| resolution | eyes ≥ 24 px apart | "Move a little closer" |
| head turn | nose offset from the eye midpoint ≤ 0.35 × eye distance | "Look straight at the camera" |

Unusable frames do not count as failed attempts.

### 4. Liveness: is it a real person? (step ③)

- Two small anti-spoofing networks, **MiniFASNetV2** and **MiniFASNetV1SE**, each look at the face at a different
  zoom: the face box enlarged 2.7× and 4×, resized to 80 × 80 pixels.
- Each outputs probabilities for "fake" and "real"; Auvora averages the "real" probability of both.
- A printed photo or a phone screen tends to score low because of moiré patterns, flat texture, screen edges and
  reflections.
- A single frame can be noisy, especially with a mask, so the decision is taken over a **sliding window** of the
  most recent face frames. In that window:
  1. enough frames must pass individually;
  2. at least 60% of them must pass;
  3. their average must reach the level's liveness threshold (0.60 at the default *high* level).
- A spoof that only occasionally passes therefore never completes.
- Frames that fail liveness are never used for matching.

**Further layers against spoofing** (all on by default):

| Layer | What it stops | How |
|---|---|---|
| **Adaptive head-turn challenge** | flat photos, screens, pre-recorded clips | the server picks a random direction; you turn your head that way and back. It is asked on **every Face ID registration**, at the **maximum** level (two turns, left and right in random order) and whenever passive liveness is borderline (within 0.20 of the threshold). Normal sign-ins stay instant |
| **Frozen-frame detection** | a still image fed in a loop, replayed captures | each face crop is fingerprinted (64 × 64 grey, SHA-1); 3 identical crops in a row fail the capture |
| **Virtual-camera blocking** | OBS, ManyCam, Snap Camera and similar injectors | the browser reports the camera's label; known virtual cameras are refused before capture starts |
| **Same-person check** | swapping faces during a capture | all frames must match each other before matching the account |

The head turn is measured from the detector's landmarks: how far the nose moves from the midpoint of the eyes,
relative to the eye distance. A turn counts above 0.22 and "back to the front" below 0.12. Turned frames are never
used for matching; the decision waits for two good frontal frames after the challenge.

Code: [`eyeauth/auth/liveness.py`](eyeauth/auth/liveness.py), [`eyeauth/auth/antispoof.py`](eyeauth/auth/antispoof.py),
[`eyeauth/auth/capture.py`](eyeauth/auth/capture.py).

### 5. Cutting out the eye band (step ④)

The network always sees the eyes in exactly the same place:

1. A **similarity transform** (rotation, uniform scale and shift) is computed that moves the two detected eye
   centres onto fixed target points, (38.29, 51.70) and (73.53, 51.50), in a 112 × 112 image. These are the eye
   positions of the standard ArcFace face template. With exactly two points the least-squares solution (Umeyama's
   method) fits them exactly, so head roll and distance are normalised.
2. The image is warped with that transform into a 112 × 112 crop.
3. Everything outside rows 30-74 is painted neutral grey. Forehead, hair, nose, mouth and chin are removed, so they
   cannot influence the result, and a mask makes no difference.

```
   112 × 112 aligned crop                      what the network sees
  ┌──────────────────────┐                   ┌──────────────────────┐
  │   forehead, hair     │                   │░░░░░░░░░░░░░░░░░░░░░░│  grey
  │  ── eye ──  ── eye ──│ ◄ rows 30-74 ►    │  ── eye ──  ── eye ──│  kept
  │        nose          │                   │░░░░░░░░░░░░░░░░░░░░░░│
  │        mouth         │                   │░░░░░░░░░░░░░░░░░░░░░░│  grey
  └──────────────────────┘                   └──────────────────────┘
```

Code: [`eyeauth/geometry.py`](eyeauth/geometry.py), with a dependency-free copy in
[`eyeauth/inference.py`](eyeauth/inference.py). A test checks that both give identical pixels.

### 6. The eye-band network (step ⑤)

The network turns the 112 × 112 eye band into a list of **512 numbers**, an *embedding*. It is built so that two
photos of the same person give similar lists and two different people give dissimilar ones. It has two parts,
about **44.6 million** learned parameters in total.

**Input.** RGB, each pixel scaled to the range −1 to 1: `(value / 255 − 0.5) / 0.5`.

**Part A: IR-50 feature extractor** (43.6 M parameters). This is a 50-layer residual convolutional network of the
"improved residual" kind used by modern face recognisers:

| Stage | Blocks | Channels | Output size | Parameters |
|---|---|---|---|---|
| stem: 3×3 conv → batch norm → PReLU | – | 64 | 112 × 112 | 1.9 K |
| stage 1 | 3 | 64 | 56 × 56 | 0.22 M |
| stage 2 | 4 | 128 | 28 × 28 | 1.12 M |
| stage 3 | 14 | 256 | 14 × 14 | 16.3 M |
| stage 4 | 3 | 512 | 7 × 7 | 13.1 M |
| output: batch norm → dropout → flatten (25,088) → fully connected → batch norm | – | 512 | vector | 12.8 M |

Each residual block works like this:
1. It computes *batch norm → 3×3 conv → batch norm → PReLU → 3×3 conv → batch norm*.
2. It adds the result to a shortcut copy of its input. The shortcut is a 1×1 convolution when the shape changes.
3. The first block of each stage uses stride 2 and halves the image size: 112 → 56 → 28 → 14 → 7.

The shortcuts let a deep network learn small corrections at every layer instead of rebuilding the signal from
scratch, which makes 50 layers trainable. Early stages respond to edges and texture such as eyelids, lashes and
iris rings; later stages respond to larger shapes such as eye spacing, brow shape and the eye-socket structure.

**Where each layer's weights come from.** The network combines layers that were initialised from a published
face model with layers that were added and trained in this project:

| Layer group | Parameters | Origin of its weights | During this project's training |
|---|---|---|---|
| stem + stages 1-3 (21 blocks) | 17.6 M | initialised from AdaFace IR-50 (pretrained, see [notes](#notes-on-pretrained-components)) | kept as initialised |
| stage 4 (3 blocks) | 13.1 M | initialised from AdaFace IR-50 | **fine-tuned** for eye-only input (stage 2 of training) |
| output layer (flatten → 512) | 12.8 M | initialised from AdaFace IR-50 | **fine-tuned** (stage 2 of training) |
| residual adapter | 1.05 M | **new, added in this project**, starts at zero | **trained** in both stages |
| eye-band preprocessing, mirror averaging, decision rules | – | **designed in this project** | calibrated on unseen people |

So 27.0 M of the 44.6 M parameters were changed by this project's training. The eye-band input, the adapter, the
training recipe and everything after the network are this project's own work.

**Part B: residual adapter** (1.05 M parameters). This is a small two-layer network on top of the 512 numbers:
*layer norm → 512 → 1024 (GELU) → 512*. Its output is **added** to its input. It starts at zero, so at first
it changes nothing; during training it learns how an eye-only view differs from a full face and corrects for it.

**Output.**
- The final vector is scaled to length 1 (L2 normalisation), so only its direction matters.
- Every frame is embedded twice, as is and mirrored left-to-right, and the two vectors are averaged. The template
  is left-right symmetric, so the mirror swaps the eyes.

Code: [`eyeauth/models/backbones.py`](eyeauth/models/backbones.py), [`eyeauth/models/adapter.py`](eyeauth/models/adapter.py);
exported to ONNX for fast inference ([`eyeauth/export_onnx.py`](eyeauth/export_onnx.py)).

### 7. How the network learned (teacher and student)

The hard part of eye recognition is getting labelled training data. Auvora sidesteps it with **knowledge
distillation**:

```
 same photo ──► full aligned face ──► TEACHER: a face network that is already very good  ──► target vector ─┐
            └─► eye band only     ──► STUDENT: the eye-band network above                  ──► its vector    ─┤
                                                                                                             ▼
                              loss = (1 − cosine(student, teacher))  +  0.1 × ArcFace margin loss
```

- **Distillation term.** For every photo, the student is pushed to produce the *same direction* as the teacher
  produces from the full face. No identity labels are needed for this part, so unlabelled photos help too.
- **Margin term (ArcFace).** Where identity labels exist, the student's vectors for one person are pulled together
  and different people are pushed apart by at least an angular margin (scale 32, margin 0.4).
- **Augmentation.** This simulates webcam reality:
  - band height varies, so different amounts of forehead and cheek are hidden;
  - eye landmarks are shifted slightly (detector error, head roll);
  - brightness, contrast, gamma and colour cast vary;
  - greyscale, low resolution, defocus and motion blur, sensor noise and JPEG quality 20-90;
  - partial occlusion inside the band (glasses frames, hair);
  - mirroring.
- **Two training stages.** First only the adapter learns, 4 epochs at learning rate 1e-3. Then the adapter, the
  last IR stage and the output layer learn together, 3 epochs at 2e-4 (1e-5 for the IR layers). AdamW, one-cycle
  schedule, batch 128.
- **Starting point and data.**
  - The IR-50 layers start from published AdaFace weights, and the same model, viewing the full face, acts as the
    teacher (see [notes](#notes-on-pretrained-components)).
  - Training used 43,617 CelebA photos of 2,221 people, plus 2,233 unlabelled photos.
  - Validation and test people were kept completely separate.
- **Selection.** The best epoch is kept by equal error rate on validation people: 4.59% at the start, 4.48% after
  training.

Code: [`eyeauth/train.py`](eyeauth/train.py), [`eyeauth/data/augment.py`](eyeauth/data/augment.py);
full details in [docs/training.md](docs/training.md) and [docs/model-card.md](docs/model-card.md).

### 8. Matching and the decision (steps ⑥-⑧)

1. **Same person in every frame.** All usable frames of a capture must match each other. Swapping people
   mid-capture fails.
2. **Probe.** The frame vectors are averaged into one vector.
3. **Looks.** Each registered look is stored as the vectors from its registration frames; its *template* is their
   average.
4. **Score.** The cosine similarity between the probe and each look's template. 1 means identical direction;
   about 0 means unrelated. The best look counts.
5. **Threshold.** The score must reach a threshold that was **measured**, not guessed:
   - *Face login with a user name* (one account checked; Python library and command line): 0.4366 at the default
     *high* level.
   - *Face ID without a user name* (every account checked): every extra account is another chance of a wrong match,
     so the threshold rises with the number of accounts. It is 0.52 up to 10 accounts, 0.60 up to 50 and 0.63 up
     to 100, and Face ID turns off above 100 accounts. The winner must also beat the runner-up by 0.05.
6. **Lockout.** Five failed attempts within 15 minutes (wrong face, spoof, mixed people or wrong password) lock
   the account for 30 minutes. Ten failed Face ID attempts from anyone within 15 minutes pause Face ID for 15
   minutes.

| Security level | Match threshold | Liveness | Wrong person accepted* | Right person rejected* |
|---|---|---|---|---|
| standard | 0.3522 | 0.50 | 0.106% | 3.6% |
| **high** (default) | **0.4366** | **0.60** | **0.009%** | 5.0% |
| maximum | 0.5085 | 0.70 | ≈0.0005% | 8.3% |

\*Per attempt, on 773 people never used for training or calibration (596,756 impostor trials), worst case: three
looks and one effective frame. Sources: [`scripts/calibrate_policy.py`](scripts/calibrate_policy.py),
[`scripts/calibrate_identification.py`](scripts/calibrate_identification.py),
[docs/results/](docs/results/).

Code: [`eyeauth/auth/pipeline.py`](eyeauth/auth/pipeline.py), [`eyeauth/auth/config.py`](eyeauth/auth/config.py).

### 9. Accounts, sessions and storage

| What | How |
|---|---|
| Passwords | **scrypt** (N = 2¹⁴, r = 8, p = 1, 16-byte salt), compared in constant time; at least 10 characters |
| Face looks | each look's vectors **AES-256-GCM** encrypted with the store key; the account and look names are bound into the encryption, so a record copied to another account cannot be decrypted |
| Database | SQLite for a single machine, **PostgreSQL** for servers (`EYEAUTH_DATABASE_URL`); the schema is created automatically |
| Sessions | random 256-bit tokens in an HttpOnly, SameSite=Strict cookie (Secure behind HTTPS); only SHA-256 hashes stored; expire after 30 minutes idle or 8 hours |
| Model file | can be stored AES-256-GCM encrypted and decrypted only in memory; a SHA-256 check refuses a tampered model |
| Photos | never written anywhere; frames live in memory only during a capture |
| Audit log | time, account, action, result and reason; never images or vectors |

Code: [`eyeauth/auth/accounts.py`](eyeauth/auth/accounts.py), [`eyeauth/auth/store.py`](eyeauth/auth/store.py),
[`eyeauth/inference.py`](eyeauth/inference.py).

### 10. Streaming capture: why it feels instant

- The browser streams small (≈18 KB) 640-pixel frames into a short-lived **capture session**, keeping two requests
  in flight so uploading overlaps analysis.
- Each frame is analysed **exactly once**. Its result (quality, liveness, vector) is kept in memory for that
  capture.
- As soon as the sliding window holds enough good frames, the decision is made **inside that same request**:
  - Face ID sign-in needs 3 good frames, and up to 3 frames are analysed in parallel;
  - registering a look needs 5.
- Nothing is uploaded or analysed twice.
- Captures expire after 60 seconds and can be used once. With several workers, capture state lives in Valkey/Redis
  (AES-GCM encrypted), so any worker can continue any capture and exactly one worker makes the decision.
- The camera starts before you click: on page load if camera permission was already granted, otherwise as your
  pointer reaches the Face ID button.

### 11. The web app

The web app is a single page with no external scripts or fonts, served by a **FastAPI** application
([`app.py`](eyeauth/auth/web/app.py)) under uvicorn.

**Server architecture:**

```
Browser ──HTTPS──► Caddy (TLS certificates, load balancing)
                     ├─► app worker ┐   FastAPI + uvicorn, stateless, models loaded once per worker
                     ├─► app worker ┼─► PostgreSQL  accounts, sessions, lockouts, encrypted templates
                     └─► app worker ┘─► Valkey      in-flight captures (encrypted, 60 s), rate limits
```

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | security level, Face ID availability |
| `POST /api/signup`, `/api/login`, `/api/logout` | accounts and sessions |
| `POST /api/capture/start`, `/api/capture/frame` | streaming capture for Face ID sign-in and look registration |
| `GET /api/me`, `POST /api/face/remove`, `/api/password`, `/api/account/delete` | profile |
| `GET /healthz`, `/readyz`, `/metrics` | liveness probe, readiness (models, database, cache), Prometheus metrics |

**Security:**
- by default it listens on 127.0.0.1; in Docker, only the HTTPS proxy is published;
- it refuses foreign Host headers (DNS rebinding) and cross-origin requests;
- rate limits per IP (sign-in, frames, other), shared across workers through Valkey/Redis;
- it caps request sizes, never logs request bodies or frames, and returns only generic error messages;
- a strict Content-Security-Policy; HSTS and Secure cookies whenever the app serves a non-local host name
  (`EYEAUTH_COOKIE_SECURE`, on in the Docker stack).

Configuration is by environment variable: `EYEAUTH_DATABASE_URL`, `EYEAUTH_REDIS_URL`, `EYEAUTH_ALLOWED_HOSTS`,
`EYEAUTH_COOKIE_SECURE`, `EYEAUTH_LEVEL`, `EYEAUTH_RATE_LIMITS`, `EYEAUTH_METRICS`, `EYEAUTH_THREADS`. See
[deploy/README.md](deploy/README.md).

**Design:**
- the 3D Auvora emblem with orbit rings and the circuit motif from the logo;
- a light app shell;
- a graphite-glass Face ID window: the full camera view in a circle, a silver tick ring that fills in a wave, and
  an instant green check.

Code: [`eyeauth/auth/web/`](eyeauth/auth/web/).

---

## Accuracy

The model was tested on people never seen in training. The threshold was fixed on validation people and never
tuned on the test sets. Full numbers: [docs/results/results.md](docs/results/results.md).

| Model | Input | LFW, 10-fold | CelebA test accuracy | CelebA test EER |
|---|---|---|---|---|
| full-face reference (teacher) | full face | 99.82% | 97.85% | 3.25% |
| **Auvora EyeAuth (`eyeband_ir50_v0.1`)** | eye band | **99.22%** | **96.07%** | **4.75%** |
| network before this project's eye-band training | eye band | 99.17% | 95.90% | 5.08% |

How to read this:
- **LFW is an optimistic test.** It is an easy celebrity benchmark that probably overlaps the starting network's
  training data, so treat the LFW figure as an upper bound.
- **CelebA test is the realistic figure.**
- **Not yet measured:** webcam capture, real masks, spoof attacks, and accuracy per demographic group.

## Speed

Informal timings from one development machine (Apple M5, 640 × 480 frames, as the browser sends them). They
are a guide, not a benchmark record like the accuracy figures in `docs/results/`; measure on your own hardware.

| Step | Time |
|---|---|
| face detection (SCRFD), Core ML | **20 ms** (CPU: 27 ms; identical landmarks) |
| liveness (two MiniFASNet networks) | 6 ms |
| eye-band network (band + mirror), Core ML | **12 ms** (CPU: 363 ms) |
| whole frame on the server | ≈ 40-50 ms |
| **Face ID sign-in, start to signed in** (HTTP API, 3 frames in flight; 8 runs) | **median 196 ms**, 151-343 ms; 8 of 8 signed in |
| registering a look | ≈ 280 ms |

What makes it fast:
- **Core ML.** Used automatically on Apple silicon for detection and for the eye network. Its outputs match the CPU
  (eye vectors: cosine 0.99998), so the calibrated thresholds still apply. Set `EYEAUTH_ACCEL=cpu` to force the CPU.
- **Analysed once, in parallel.** Each frame is analysed once, and up to 3 frames are analysed at the same time.
  Only the final decision is serialised, and exactly one frame makes it.
- **Decision on the last frame.** The decision is made inside the request that completes the set. Nothing is
  uploaded twice.
- **Camera already warm.** When camera permission was granted before, the camera starts as soon as the sign-in page
  opens. Otherwise it starts when your pointer reaches *Face ID*.
- **Warm models.** All models run once at server start-up, so the first sign-in is not slower.

The sign-in times above were measured with press photos sent through the API, not with a live webcam. In real use,
camera start-up and how quickly you face the camera add to them.

## Using it from code and the command line

```python
import cv2
from eyeauth.auth import EyeAuthPipeline

with EyeAuthPipeline() as auth:                       # loads models, keys and the encrypted store
    auth.register("alice", "Natural", [cv2.imread(p) for p in ["a1.jpg", "a2.jpg", "a3.jpg"]])
    print(auth.identify([cv2.imread("masked.jpg")] * 3))   # Face ID without a user name
    print(auth.verify("alice", [cv2.imread("masked.jpg")] * 3))  # with a user name
```

```bash
python -m eyeauth.auth register alice Natural f1.jpg f2.jpg f3.jpg
python -m eyeauth.auth verify alice p1.jpg p2.jpg p3.jpg         # exit code 0 = match
python -m eyeauth.auth show alice | list | audit alice | delete alice
python -m eyeauth.inference compare a.jpg b.jpg --eyes 120,140,190,138 --eyes 98,120,170,121
```

**Main environment variables:**

| Variable | Sets |
|---|---|
| `EYEAUTH_LEVEL` | security level: `standard`, `high` or `maximum` |
| `EYEAUTH_MODEL`, `EYEAUTH_MODEL_KEY` or `EYEAUTH_MODEL_KEY_FILE`, `EYEAUTH_MODEL_SHA256` | the model file, its key and its expected hash |
| `EYEAUTH_DB`, `EYEAUTH_STORE_KEY_FILE` | the database and the template-store key |
| `EYEAUTH_ACCEL=cpu` | forces the CPU instead of Core ML |

Rules, reason codes and the web API: [docs/authentication.md](docs/authentication.md).

## Training and evaluating a model

```bash
pip install -e ".[train,dev]"
python -m eyeauth.data.download                       # you accept each dataset's and model's terms
python -m eyeauth.data.prep celeba && python -m eyeauth.data.prep lfw
python -m eyeauth.teacher_cache --teacher adaface
python -m eyeauth.train --name ada_s1 --backbone adaface --teacher adaface --stage 1 --epochs 4
python -m eyeauth.train --name ada_s2 --backbone adaface --teacher adaface --stage 2 --init ada_s1 --epochs 3 --lr 2e-4 --backbone-lr 1e-5
python -m eyeauth.evaluate --model run:ada_s2 --model raw-eyes:adaface --model teacher:adaface
python scripts/calibrate_policy.py --run ada_s2 && python scripts/calibrate_identification.py --emb <embeddings.npz>
python -m eyeauth.export_onnx --run ada_s2 --out models/eyeband_ir50_v0.1.onnx
python -m pytest
```

## Repository layout

```
eyeauth/
  auth/                 sign-in system
    pipeline.py           decisions: register, add look, verify, Face ID (identify), lockout
    capture.py            streaming capture sessions (memory or Valkey/Redis state)
    antispoof.py          head-turn challenge, frozen-frame and virtual-camera checks
    accounts.py           sign up, passwords, sessions, profile
    locator.py            face detection + photo-quality checks
    liveness.py           MiniFASNet passive liveness
    store.py              encrypted store on SQLite or PostgreSQL (looks, sessions, lockouts, audit)
    config.py, reasons.py security levels and thresholds; reason codes and messages
    web/                  FastAPI app (app.py) + static/ HTML, CSS, JS, brand assets
    __main__.py           command line
  inference.py          eye-band preprocessing, ONNX runtime (CUDA/Core ML/DirectML/CPU), encryption, integrity
  detection.py          face detector set-up and face selection
  geometry.py           alignment and eye-band geometry
  models/               IR-50 network and residual adapter (PyTorch)
  data/                 downloads, detection and alignment cache, augmentation, datasets
  train.py, evaluate.py, metrics.py, export_onnx.py, teacher_cache.py, embed.py
scripts/                threshold calibration, full experiment pipeline (run_all.sh), llms-full.txt builder
tests/                  71 tests (geometry, metrics, encryption, pipeline, accounts, anti-spoofing, HTTP API,
                        PostgreSQL and Redis backends; the 4 backend tests skip unless EYEAUTH_TEST_PG_URL /
                        EYEAUTH_TEST_REDIS_URL are set)
deploy/                 Docker Compose stack: Caddy 2.11, app workers, PostgreSQL 19, Valkey 9; deployment guide
  oracle/               one-script setup for an Oracle Cloud Always Free VM
SETUP.md                every setup command: local, development, production, Oracle Cloud
Dockerfile              production image (non-root, read-only, health check)
docs/                   MkDocs site: architecture, authentication guide, FAQ, model card, training guide, results,
                        release notes, assets
models/                 README and manifest only (weights are not distributed)
```

## Security, privacy and limitations

- **Biometric data.** Eye images and vectors identify people. Use Auvora only with informed consent and a lawful
  basis (for example GDPR Art. 9, BIPA, India's DPDP Act). Store vectors encrypted, never photos, and let people
  delete their data (Profile → Delete account).
- **What 1.0.0 does and does not promise.** The software is stable and built to run as a service. Passive
  liveness, the head-turn challenge, replay detection and virtual-camera blocking make photo, screen and simple
  injection attacks much harder, but no software liveness stops every attack: 3D masks and skilled video replays
  are not covered, and there has been no independent presentation-attack test or security review. For sensitive
  data, use Auvora as one factor alongside a password or a hardware key. Before a public launch, work through the
  [production checklist](deploy/README.md#production-checklist).
- **Face ID scale.** Face ID without a user name is calibrated up to 100 accounts. Beyond that it switches off and
  people sign in with their password (or, through the Python library, with face + user name).
- **Conditions that lower accuracy:** sunglasses, closed eyes, strong head turns, heavy eye make-up and very small
  faces.
- Report vulnerabilities privately: [SECURITY.md](SECURITY.md).

## Licence

- **Source code and documentation:** Apache License 2.0, Copyright 2026 Utkarsh Verma ([LICENSE](LICENSE),
  [NOTICE](NOTICE)).
- **Model weights are not included in this repository** ([models/README.md](models/README.md)).
- **Third-party code** keeps its own licence. For example, the IR-50 definition adapted from AdaFace/CVLFace is
  MIT, Copyright (c) 2022 Minchul Kim.
- **Model weights and datasets** are not included and are **not** Apache-licensed. Trained weights inherit the
  non-commercial terms of AdaFace/WebFace, CelebA and InsightFace's models. Encryption does not change that.

Details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This section is not legal advice.

## Notes on pretrained components

The eye-band model and the sign-in system are this project's work. The following published components are used
inside it. They are credited here as their licences require.

| Component | How it is used | Licence / terms |
|---|---|---|
| **AdaFace IR-50** (WebFace4M), Kim et al., CVPR 2022, via CVLFace | initial weights for the IR-50 layers of the eye-band network (see the layer table above); the same model on the full face is the training teacher | code MIT, Copyright (c) 2022 Minchul Kim (the IR-50 definition in `eyeauth/models/backbones.py` is adapted from it); weights follow WebFace's non-commercial research terms |
| **InsightFace** SCRFD detector (`det_10g`) and 112 × 112 alignment template | face box and five landmarks for every frame; the eye target positions of the eye band | code MIT (InsightFace Contributors); pretrained models non-commercial research only |
| **MiniFASNet** (Silent-Face-Anti-Spoofing, Minivision) | passive liveness models, used unchanged | Apache 2.0 |
| **CelebA**, **LFW** | training data and test benchmarks | research use; CelebA forbids commercial use of derived data |

Because of these terms:
- Trained weights are **not** distributed and are **not** Apache-licensed.
- Commercial use of a trained model needs a retrain on data and weights you hold rights to; the code supports that.

**Acknowledgment.** Auvora EyeAuth builds upon InsightFace, an open-source face analysis project. We acknowledge and
credit the original InsightFace developers. The original InsightFace source code and pretrained model weights are
subject to their respective licensing terms.

Full notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [NOTICE](NOTICE).

## References: where the ideas come from

| Idea used in Auvora | Taken from |
|---|---|
| Recognising people from the eye region (periocular biometrics) | U. Park, A. Ross, A. K. Jain, *Periocular Biometrics in the Visible Spectrum*, IEEE Transactions on Information Forensics and Security, 2011 |
| Residual networks and shortcut connections | K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016 |
| IR-50 face network, 112 × 112 alignment template, additive angular margin loss | J. Deng, J. Guo, N. Xue, S. Zafeiriou, *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019; InsightFace project |
| Starting weights and IR-50 implementation | M. Kim, A. K. Jain, X. Liu, *AdaFace: Quality Adaptive Margin for Face Recognition*, CVPR 2022; CVLFace |
| Teacher-student training without labels | G. Hinton, O. Vinyals, J. Dean, *Distilling the Knowledge in a Neural Network*, 2015 |
| Face detection with five landmarks (SCRFD, `det_10g`) | J. Guo et al., *Sample and Computation Redistribution for Efficient Face Detection*, ICLR 2022; InsightFace |
| Passive liveness models (MiniFASNet) | Minivision, *Silent-Face-Anti-Spoofing* (Apache 2.0) |
| Two-point similarity alignment | S. Umeyama, *Least-Squares Estimation of Transformation Parameters Between Two Point Patterns*, IEEE TPAMI, 1991 |
| Alternative lightweight backbone (evaluated) | A. George et al., *EdgeFace: Efficient Face Recognition Model for Edge Devices*, IEEE T-BIOM, 2024 |
| Optimiser and schedule | I. Loshchilov, F. Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019; L. N. Smith, N. Topin, *Super-Convergence*, 2019 |
| Training and test data | Z. Liu et al., *Deep Learning Face Attributes in the Wild* (CelebA), ICCV 2015; G. B. Huang et al., *Labeled Faces in the Wild*, 2007 |
| Password hashing | C. Percival, *Stronger Key Derivation via Sequential Memory-Hard Functions* (scrypt), 2009 |
| Template and model encryption | NIST SP 800-38D, *Galois/Counter Mode (GCM)* |
| Streaming capture, same-person check across frames, step-up before face changes, lockout, live guidance | the face-authentication module of the QuickFlow platform |
| Tick-ring Face ID interaction | the familiar circular progress pattern of phone face-unlock screens |
| Community guidelines | Contributor Covenant 2.1 |

## Acknowledgments

Thanks to the InsightFace, AdaFace/CVLFace, EdgeFace (Idiap Research Institute) and Silent-Face-Anti-Spoofing
(Minivision) authors and the creators of CelebA and LFW, and to the teams behind ONNX Runtime, PyTorch, timm and
OpenCV.
