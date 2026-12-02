# Eye-based authentication

`eyeauth.auth` turns the eye-band model into a sign-in system: 1:1 checks against a named account, and Face ID
(1:N, no user name) for up to 100 accounts. It provides:
- accounts with up to **3 face variants** (for example: natural, glasses, mask);
- **passive liveness** on every frame, plus **active anti-spoofing**: an adaptive head-turn challenge, frozen-frame
  detection and virtual-camera blocking;
- **multi-frame** capture with a same-person check;
- **signed-in sessions** for the web app, and **step-up confirmation** (a short-lived single-use token from a
  successful login) before faces are changed through the Python library;
- **lockout** after repeated failures;
- **encrypted templates** and an **audit log**.

It runs locally (library, CLI and web app on 127.0.0.1), or as a multi-user web service behind an HTTPS proxy with
PostgreSQL and Valkey/Redis (see [deploy/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/deploy/README.md)).

```
3-5 webcam frames ─► per frame: quality checks ─► passive liveness ─► eye band ─► 512-d vector
                                                                                   │
            request rules: enough live frames · same person in all frames · mean liveness ≥ level
            web capture also: no frozen frames · head-turn challenge when required · no virtual camera
                                                                                   │
           score = best cosine(mean probe, variant template) over the account's variants (≤ 3)
                                                                                   │
                       score ≥ level threshold ─► match + single-use step-up token
```

## Security levels

Thresholds are calibrated for the **exact decision rule** on 773 people never used for training or calibration
(596,756 impostor trials). They use the worst case of 3 variants and 1 effective login frame. Webcam frames taken
a fraction of a second apart are nearly identical, so averaging them does not lower the error rates.

| Level | Match threshold | Liveness | False accepts (test) | False rejects (test) | Use |
|---|---|---|---|---|---|
| standard | 0.3522 | 0.50 | 0.106% | 3.6% | convenience, low risk |
| **high** (default) | **0.4366** | **0.60** | **0.009%** | 5.0% | sensitive data |
| maximum | 0.5085 | 0.70 | 0.0005% (3 seen) | 8.3% | most sensitive; expect retries |

- A false accept is the wrong person getting in on one attempt. With the 5-failure lockout, an attacker gets at
  most 5 attempts per 30 minutes.
- The maximum level's rate rests on only 3 observed false accepts, so it is an estimate.
- The model's pair-level strict threshold (0.3083, see the [model card](model-card.md)) is not used for sign-in.
  With 3 variants it would accept the wrong person 0.30% (1 login frame) to **0.40%** (3 login frames) of the time
  on the same test set, which is why the sign-in thresholds are calibrated for the decision rule itself.
- Full numbers: [docs/results/policy_calibration.json](results/policy_calibration.json). Reproduce them with
  `scripts/calibrate_policy.py`.

Choose the level with `--level` (web or CLI), `EYEAUTH_LEVEL`, or `AuthConfig(level=...)`.

## Face-only login (1:N)

The **Face ID** button on the sign-in screen recognises you without a user name: it compares your eyes with every
account. Each extra account is another chance for a wrong match, so the safeguards scale with the number of accounts:

| Accounts registered | Threshold | Stranger accepted (test) | Wrong account accepted (test) | Right person accepted (test) |
|---|---|---|---|---|
| up to 10 | 0.52 | 0.002% | 0.0006% | 91% |
| up to 50 | 0.60 | 0.006% | 0.006% | 83% |
| up to 100 | 0.63 | 0.015% | 0.015% | 77% |
| more than 100 | face-only login turned off | | | |

These numbers come from 309,200 trials per row on people never used for calibration, with one effective frame and
hard celebrity photos. Logins from the same webcam usually score well above these thresholds.
The rows are calibrated for strangers to be accepted about 1 in 10,000 times per attempt on validation people;
the 100-account row reached 1.5 in 10,000 on test, so treat that size as the limit. Source:
[results/identification_calibration.json](results/identification_calibration.json) and
`scripts/calibrate_identification.py`.

Other safeguards:
- The best account must beat the runner-up by at least 0.05; otherwise the attempt is refused as `ambiguous`.
- Account lockouts apply.
- 10 failed face-only logins within 15 minutes (any face) pause face-only login for everyone for 15 minutes.
  This stops trying faces against all accounts. Password sign-in keeps working.
- A failed face-only login returns no score and no account name.

**Face login with a user name** (1:1) compares with one account only. It uses the lower level threshold (0.4366
at high) and is the safer choice when many people are registered. It is available through the Python library
(`EyeAuthPipeline.verify`) and the command line; the web app offers password sign-in and Face ID.

## Setup

```bash
pip install -e ".[auth]"            # library, CLI and local web app: cryptography, insightface, FastAPI, uvicorn
pip install -e ".[server]"          # multi-worker service: also redis, psycopg, prometheus-client
python -m eyeauth.auth init         # creates .cache/keys/store.key (chmod 600). Back it up.
```

PostgreSQL and Valkey/Redis are optional. Without them the web app uses SQLite (`.cache/eyeauth.db`) and keeps captures
and rate limits in memory, which is enough for one process.

| Variable | Meaning | Default |
|---|---|---|
| `EYEAUTH_DATABASE_URL` or `EYEAUTH_DB` | a `postgresql://` URL (PostgreSQL) or a SQLite path | `.cache/eyeauth.db` |
| `EYEAUTH_REDIS_URL` | `redis://…` (Redis or Valkey): shares captures and rate limits between worker processes | in memory |
| `EYEAUTH_ALLOWED_HOSTS` | comma-separated host names the app answers | `127.0.0.1,localhost` |
| `EYEAUTH_COOKIE_SECURE` | `1` = session cookie only over HTTPS, and HSTS | on unless every allowed host is local |
| `EYEAUTH_LEVEL` | `standard`, `high` or `maximum` | `high` |
| `EYEAUTH_RATE_LIMITS` | requests per minute per client IP, by group | `auth=20,frames=1200,other=300` |
| `EYEAUTH_METRICS` | `1` = Prometheus metrics at `/metrics` | off |
| `EYEAUTH_THREADS` | ONNX Runtime threads per worker | 4 |
| `EYEAUTH_ACCEL` | `cpu` = run everything on the CPU | fastest available provider |
| `EYEAUTH_STORE_KEY` / `EYEAUTH_STORE_KEY_FILE` | store key as hex, or its file | `.cache/keys/store.key` |
| `EYEAUTH_MODEL`, `EYEAUTH_MODEL_KEY` / `EYEAUTH_MODEL_KEY_FILE`, `EYEAUTH_MODEL_SHA256` | eye-band model, its key and expected hash | `models/…`, `.cache/keys/model.key` |
| `EYEAUTH_LIVENESS_DIR` | MiniFASNet models | `models/liveness` |

Required local files (git-ignored; see [models/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/models/README.md)):
- `models/eyeband_ir50_v0.1.onnx.enc` and its key in `.cache/keys/model.key` (or `EYEAUTH_MODEL_KEY` /
  `EYEAUTH_MODEL_KEY_FILE`); a plain `.onnx` also works.
- `models/liveness/*.onnx`: MiniFASNet anti-spoofing models. Without them the pipeline refuses to start
  (fail-closed).

## Web app

The web app is a FastAPI application (`eyeauth/auth/web/app.py`, `create_app`). For local use, run it with uvicorn
through:

```bash
python -m eyeauth.auth.web [--level high] [--port 8765] [--workers 1]   # open http://127.0.0.1:8765
```

For production (HTTPS with Caddy, several workers, PostgreSQL and Valkey, health checks and metrics), follow
[deploy/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/deploy/README.md) and `deploy/docker-compose.yml`.

1. **Sign up:** choose a user name and a password (at least 10 characters). You are signed in straight away.
2. **Profile → Face ID:** pick a look (Natural, Glasses, Mask / covered, Low light or your own name). The camera
   opens and captures **automatically**:
   - every frame is checked live, with guidance such as "Move a little closer", "Look straight at the camera" or
     "Hold still";
   - good frames fill the progress ring;
   - an arrow then asks you to turn your head to one side and look back (every look registration does this);
   - when the ring is full, the look is saved.

   You can register up to 3 looks. A new look must match your existing ones, and must not match another account.
3. **Sign out**, then **Face ID** on the sign-in screen: look at the camera and you are signed in. If the liveness
   score is borderline, or at the maximum level, an arrow asks for a head turn first. Signing in with user name and
   password always works too.

**Accounts and sessions**
- Passwords are hashed with scrypt.
- Wrong passwords count towards the same account lockout as failed face checks.
- Sessions are HttpOnly, SameSite=Strict cookies that end after 30 minutes idle or 8 hours. Only token hashes are
  stored.
- Face changes and account changes need a signed-in session; deleting the account also asks for the password.

**Server**
- Listens on 127.0.0.1:8765 by default. Behind a proxy, set `EYEAUTH_ALLOWED_HOSTS` to the public host name.
- Refuses other Host headers (400) and cross-origin POST requests (403), caps request (16 MB) and frame (3 MB)
  sizes, and rate-limits each client IP (429).
- Sends security headers: CSP, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, a camera-only
  `Permissions-Policy`, and HSTS when secure cookies are on.
- Has no access log and returns generic errors.
- Frames are processed in memory and never stored. With Redis, the per-frame analysis results (not the frames) are
  kept encrypted until the capture ends.
- `/healthz` and `/readyz` (models, database, Redis) for health checks; `/metrics` only with `EYEAUTH_METRICS=1`.

## Anti-spoofing

Several layers work together. None of them is a guarantee on its own.

| Layer | What it checks | Where | Result when it fails |
|---|---|---|---|
| Passive liveness | two MiniFASNet models score every face frame; over a sliding window the mean must reach the level (0.50 / 0.60 / 0.70) and ≥ 60% of frames must pass | `liveness.py`, `capture.py`, `pipeline.py` | `liveness_failed` (counted) |
| Head-turn challenge | the server picks a random direction; the person turns (signed head turn ≥ 0.22) and looks back (≤ 0.12); then 2 more good frontal frames | `antispoof.py`, `capture.py` | `challenge_failed` (counted) after 120 frames without completing it |
| Frozen frames | a SHA-1 fingerprint of a 64 × 64 grey crop of the face in every frame; real cameras add noise, so 3 identical crops in a row (`frozen_max`) mean a still image is being fed in | `antispoof.py`, `pipeline.py`, `capture.py` | `replay_suspected` (counted) |
| Virtual cameras | the browser sends the camera's label (`camera_label`) at capture start; known virtual-camera software (OBS, ManyCam, Snap Camera, XSplit and others) is refused | `antispoof.py`, `capture.py` | `virtual_camera`; no capture is opened |
| Same person | every pair of frames must match at the standard threshold | `pipeline.py` | `inconsistent_frames` (counted) |

When the challenge is asked (`active_liveness`):

| Setting | Challenge |
|---|---|
| `adaptive` (default) | every look registration; every capture at the maximum level; and when the passive score is borderline (mean liveness < level threshold + `challenge_margin` 0.20, so below 0.80 at high) |
| `always` | every capture |
| `off` | never |

- One turn is asked; at the maximum level two turns in opposite directions, so one recorded turn cannot pass.
- Directions use cryptographic randomness and are given from the person's point of view.
- The camera label is reported by the client. Blocking it stops casual misuse only; it is not a security boundary.
- Other settings in `AuthConfig`: `challenge_turn`, `challenge_frontal`, `challenge_frames_after`, `frozen_max`,
  `block_virtual_cameras`.

## Streaming capture API (used by the web app)

The web app opens a capture with `POST /api/capture/start` (sending `purpose` and the camera's `camera_label`) and
then streams frames to `POST /api/capture/frame`. Request and answer fields are listed in
[Architecture: HTTP API](ARCHITECTURE.md#12-http-api).

Rules:
- Each frame is analysed once.
- Liveness is judged over a sliding window of recent face frames.
- Login completes after 3 good frames, a look registration after 5.
- Captures expire after 60 seconds, hold at most 200 frames, are single use, and an enrolment capture is bound to
  the signed-in user. The web client stops sending after 40 seconds.
- Capture state is in memory for one process, or in Redis/Valkey (AES-256-GCM, key derived from the store key
  with HKDF) so that any worker can take the next frame.
- Typical server time is about 40-50 ms per frame on Apple silicon with Core ML (detection 20 ms, eye-band
  network 12 ms). Detection and the eye-band network use the first available of CUDA, Core ML and DirectML, else
  the CPU (`EYEAUTH_ACCEL=cpu` forces the CPU); liveness runs on the CPU.
- Up to 3 frames of a capture are analysed in parallel; exactly one claims the decision (also across workers), and
  the others get `"finalizing": true`.
- Median Face ID sign-in: 196 ms from start to signed in, without a head-turn challenge.

## Command line (local operator)

```bash
python -m eyeauth.auth register alice Natural f1.jpg f2.jpg f3.jpg f4.jpg f5.jpg
python -m eyeauth.auth add-variant alice "Mask / covered" m1.jpg m2.jpg m3.jpg
python -m eyeauth.auth verify alice p1.jpg p2.jpg p3.jpg      # exit code 0 = match
python -m eyeauth.auth show alice
python -m eyeauth.auth audit alice --limit 20
python -m eyeauth.auth delete alice [--variant Glasses]
```

The CLI acts as the trusted local operator: `add-variant` and `delete` do not need a step-up login.

## Python

```python
from eyeauth.auth import EyeAuthPipeline, AuthConfig

with EyeAuthPipeline(config=AuthConfig(level="high")) as auth:
    auth.register("alice", "Natural", frames)                 # list of BGR numpy images (3-8)
    r = auth.verify("alice", frames)
    if r["ok"]:
        auth.add_variant("alice", "Glasses", frames, step_up_token=r["step_up_token"])
```

Every result is a dict: `ok`, `reason` (see `eyeauth/auth/reasons.py`), `message` (safe to show), and where
relevant `score`, `threshold`, `variant`, `liveness`, `frames`, `attempts_left`.

## Rules

| Situation | Rule | Reason code |
|---|---|---|
| Photo quality, per frame | exactly one clear face (a second face with ≥ 30% of the main face's area is refused); detector confidence ≥ 0.5; face width 10-60% of the frame; eyes ≥ 24 px apart; head-turn ratio ≤ 0.35. Bad frames are skipped | `no_face`, `multiple_faces`, `low_confidence`, `too_far`, `too_close`, `too_small`, `head_turned` |
| Liveness, per request | mean liveness of the face frames ≥ level, and ≥ 60% of frames pass individually; only passing frames are used | `liveness_failed` |
| Frozen frames (web capture) | 3 byte-identical face crops in a row | `replay_suspected` |
| Head-turn challenge (web capture) | when required, turn(s) completed and 2 good frontal frames within 120 frames | `challenge_failed` |
| Virtual camera (web capture start) | camera label matches known virtual-camera software | `virtual_camera` |
| Enough frames | ≥ 3 usable live frames | `not_enough_frames` or the main quality reason |
| Same person | every pair of usable frames must match at the standard threshold | `inconsistent_frames` |
| Register | new name only; the eyes must not match another account | `already_enrolled`, `duplicate` |
| Add variant | web: signed-in session; library: step-up token from a login in the last 5 minutes (single use, bound to the account); at most 3 variants; unique name; must match an existing variant of the account; must not match another account | `step_up_required`, `variant_limit`, `variant_exists`, `not_same_person`, `duplicate` |
| Face-only login | best account ≥ threshold for the number of accounts; margin ≥ 0.05 over the runner-up; account not locked; ≤ 100 accounts | `match`, `not_recognised`, `ambiguous`, `identify_unavailable`, `no_accounts` |
| Face login with user name (library / CLI) | best variant score ≥ level threshold | `match`, `no_match`, `not_enrolled` |
| Lockout | counted problems are `liveness_failed`, `inconsistent_frames`, `replay_suspected` and `challenge_failed` (`COUNTED_PROBLEMS` in `pipeline.py`). Account: 5 failures (wrong password, `no_match`, or a counted problem in a 1:1 login) within 15 minutes lock it for 30 minutes. Face ID: 10 failures (`not_recognised`, `ambiguous`, or a counted problem) within 15 minutes pause it for 15 minutes. A success clears the account's count. Unusable photos, `virtual_camera` and failed registrations are not counted | `locked_out`, `identify_unavailable` |
| Rate limit (web) | per client IP and minute: `auth` 20 (sign up, sign in, capture start, password, delete), `frames` 1200, `other` 300 | `rate_limited` (HTTP 429) |
| Delete | web: signed-in session, plus the password for the whole account; library: step-up token; CLI: operator; removing the last variant deletes the account | `deleted`, `variant_not_found` |

## Storage and privacy

- **Templates.** Each variant's eye vectors are AES-256-GCM encrypted with the store key. The account name and
  variant name are bound into the encryption, so a template moved to another account or variant cannot be
  decrypted.
- **Step-up tokens.** Stored only as SHA-256 hashes, expire after 5 minutes, and are single use.
- **Audit log.** Time, account, action, result, reason and score; never images or vectors.
- **Database.** SQLite `.cache/eyeauth.db` (`chmod 600`, git-ignored) by default, or PostgreSQL when
  `EYEAUTH_DATABASE_URL` starts with `postgresql://`. Both use the same tables and encryption. A v1 SQLite database
  is migrated automatically; the old single template becomes the variant "Natural".
- **Capture state.** In memory, or in Redis/Valkey encrypted with AES-256-GCM, and deleted when the capture ends or
  expires. It holds eye vectors and per-frame scores, never images.

## Limits

- The anti-spoofing layers reduce photo, screen, still-image and casual virtual-camera attacks. They do not stop
  every attack. Not covered:
  - 3D masks;
  - skilled video replay or deep-fake video that follows the head-turn instruction;
  - injected streams that add noise or motion, or a client that reports a false camera label.

  The anti-spoofing has not been tested against ISO/IEC 30107-3 (presentation attack detection). The reference
  eye-band model is research-only and not distributed (see [models/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/models/README.md)). For sensitive data, use EyeAuth as one
  factor together with a password, a hardware key or a device-bound credential.
- Anyone who can reach the web app can create an account. Looks of an existing account can only be changed by
  its signed-in owner.
- Sign-up says when a user name is taken, and the library and CLI return `not_enrolled`, so account names can be
  probed. Rate limits slow this down but do not hide it.
- Face-only login is limited to 100 accounts and is less strict per account than face login with a user name.
- Liveness was checked on real photos (94% pass at 0.6) and on synthetic masks (60% of frames pass at 0.6). That is
  why liveness is judged over the whole request and not per frame. Measure it with your own camera and masks; if
  masked logins fail liveness too often, use `--level standard`.
