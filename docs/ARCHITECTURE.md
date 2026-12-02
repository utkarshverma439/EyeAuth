# Auvora EyeAuth: architecture and flows

This document describes the whole project:
1. system context;
2. layers and modules;
3. what happens to one camera frame;
4. every runtime flow;
5. the capture session lifecycle;
6. the decision logic;
7. the data model;
8. security boundaries;
9. the eye-band model;
10. the offline training pipeline;
11. runtime and deployment;
12. the HTTP API.

The diagrams use Mermaid and render on GitHub and on the documentation site.

---

## 1. System context

```mermaid
flowchart LR
    user(["Person at the computer"])
    subgraph client["Browser"]
        ui["Web app<br/>index.html · app.js · styles.css"]
        cam["Camera<br/>getUserMedia · track label"]
    end
    proxy["Caddy · production only<br/>HTTPS · load balancing"]
    subgraph server["EyeAuth worker · FastAPI + uvicorn · Python"]
        http["HTTP layer<br/>web/app.py · guard middleware · rate limiter"]
        app["Application<br/>accounts.py · capture.py"]
        core["Decision core<br/>pipeline.py · antispoof.py · config.py · reasons.py"]
        vision["Perception<br/>locator.py · liveness.py · inference.py"]
    end
    subgraph state["State"]
        db[("Encrypted store · store.py<br/>SQLite (local) or PostgreSQL")]
        kv[("Captures + rate limits<br/>in memory (local) or Valkey / Redis")]
    end
    subgraph files["Model and key files · git-ignored"]
        models["models/<br/>eye-band ONNX (encrypted)<br/>liveness ONNX ×2"]
        keys["Keys<br/>.cache/keys/model.key · store.key<br/>or environment variables"]
        det["SCRFD detector<br/>~/.insightface or INSIGHTFACE_ROOT"]
    end
    subgraph offline["Offline · training workstation"]
        train["Training pipeline<br/>eyeauth/data · train.py · evaluate.py"]
        calib["Calibration<br/>scripts/calibrate_*.py"]
    end

    user --> cam --> ui
    ui -- "JSON · session cookie" --> proxy --> http
    ui -. "local use: 127.0.0.1:8765" .-> http
    http --> app --> core --> vision
    http --> kv
    app --> kv
    core --> db
    app --> db
    vision --> models
    vision --> det
    core -.-> keys
    db -.-> keys
    train -- "exported ONNX" --> models
    calib -- "thresholds" --> core
```

- **Local use:** one process on 127.0.0.1:8765, SQLite, captures and rate limits in memory.
- **Production:** Caddy in front of several stateless workers, PostgreSQL for accounts and templates, Valkey (or
  Redis) for captures and rate limits. See [section 11](#11-runtime-and-deployment).

## 2. Layers and modules

```mermaid
flowchart TB
    subgraph L1["Presentation"]
        A1["static/index.html<br/>screens: sign in · sign up · profile · Face ID window"]
        A2["static/app.js<br/>routing · forms · streaming capture · camera label · challenge arrow"]
        A3["static/styles.css<br/>brand, light app, graphite Face ID window"]
    end
    subgraph L2["Transport"]
        B1["web/app.py · FastAPI<br/>routes · cookies · Host/Origin checks · size limits<br/>rate limits · security headers · health and metrics"]
        B2["web/__main__.py<br/>uvicorn runner"]
    end
    subgraph L3["Application"]
        C1["accounts.py<br/>sign up · password sign in · sessions · profile · delete"]
        C2["capture.py<br/>streaming captures · sliding-window liveness<br/>challenge and frozen-frame checks · single decision"]
    end
    subgraph L4["Decision core"]
        D1["pipeline.py<br/>register · add look · verify 1:1 · identify 1:N · lockout · audit"]
        D2["antispoof.py<br/>head-turn challenge · frame fingerprints · virtual-camera labels"]
        D3["config.py<br/>security levels · thresholds · limits · challenge settings"]
        D4["reasons.py<br/>reason codes · user messages"]
    end
    subgraph L5["Perception"]
        E1["locator.py<br/>SCRFD face + 5 landmarks · quality rules · signed head turn"]
        E2["liveness.py<br/>MiniFASNet ×2 · crop scales 2.7 / 4.0"]
        E3["inference.py<br/>eye-band alignment · ONNX Runtime provider choice<br/>model encryption · SHA-256"]
    end
    subgraph L6["Persistence and crypto"]
        F1["store.py<br/>SQLite or PostgreSQL · users · looks · sessions<br/>attempts · audit · AES-256-GCM"]
        F2["capture stores<br/>MemoryCaptureStore · RedisCaptureStore (AES-256-GCM)"]
    end
    L1 --> L2 --> L3 --> L4 --> L5
    L4 --> L6
    L3 --> L6
```

| Module | Responsibility | Key facts |
|---|---|---|
| `web/app.py` | HTTP API, static files, cookies | FastAPI app built by `create_app`; `TrustedHostMiddleware` refuses foreign Host (400); guard middleware refuses cross-origin POST (403) and bodies over 16 MB (413), applies rate limits (429) and security headers; 3 MB per frame, frames larger than 1920 px are scaled down; no access log; generic errors; `/healthz`, `/readyz`, optional `/metrics` |
| `web/__main__.py` | local runner | `python -m eyeauth.auth.web` starts uvicorn on 127.0.0.1:8765 (`--host`, `--port`, `--workers`, `--level`) |
| `accounts.py` | accounts and sessions | scrypt (2¹⁴, 8, 1); passwords ≥ 10 characters; sessions 30 min idle / 8 h max |
| `capture.py` | streaming capture | frames analysed once and in parallel; window `max(need+2, 5)`; login needs 3 good frames, a look 5; 60 s TTL; ≤ 200 frames; single use; `claim` lets exactly one frame (on any worker) decide; state in memory or in Valkey/Redis |
| `antispoof.py` | active anti-spoofing | random head-turn directions; challenge progress from the signed head turn; SHA-1 fingerprints of face crops; virtual-camera label list |
| `pipeline.py` | every decision | same-person check; best-of-looks cosine; 1:N threshold grows with the number of accounts; margin 0.05; lockouts (`COUNTED_PROBLEMS`) |
| `locator.py` | detection and quality | one face (a second face with ≥ 30% of the main face's area is refused); confidence ≥ 0.5; face width 10-60%; eyes ≥ 24 px apart; head-turn ratio ≤ 0.35 |
| `liveness.py` | passive anti-spoofing | two MiniFASNet models, averaged probability that the face is real; fail-closed if no model loads |
| `inference.py` | eye-band network runtime | 2-point alignment to 112 × 112, rows 30-74 kept; band + mirror; fastest ONNX Runtime provider (CUDA, Core ML, DirectML, then CPU); encrypted model decrypted in memory |
| `store.py` | persistence | SQLite file path or `postgresql://` URL (`PostgresDB` adapter, psycopg pool); per-look AES-256-GCM bound to account and look names; token hashes only; v1 → v2 migration |

## 3. What happens to one camera frame

```mermaid
flowchart TD
    F["640 × 480 JPEG frame<br/>from the browser"] --> D["Decode · ≤ 3 MB<br/>≈1 ms"]
    D --> DET["SCRFD detection<br/>Core ML ≈20 ms"]
    DET --> Q1{"Exactly one<br/>clear face?"}
    Q1 -- "no face / 2 people /<br/>low confidence" --> H["Hint to the user<br/>no vector, not a failure"]
    Q1 -- yes --> Q2{"Distance, size,<br/>head turn OK?"}
    Q2 -- no --> H
    Q2 -- yes --> LV["Liveness: MiniFASNet ×2<br/>≈6 ms"]
    LV --> Q3{"Real face<br/>≥ level threshold?"}
    Q3 -- no --> R["Recorded as a face frame<br/>that failed liveness"]
    Q3 -- yes --> AL["Align on both eye centres<br/>grey outside rows 30-74"]
    AL --> NET["Eye-band network<br/>band + mirror · Core ML ≈12 ms"]
    NET --> V["512-number unit vector"]
    DET -. "face box found" .-> FP["Signed head turn<br/>64 × 64 grey crop → SHA-1 fingerprint"]
    H --> W["Capture records<br/>memory or Valkey/Redis (encrypted)"]
    R --> W
    V --> W
    FP --> W
    W --> FZ{"3 identical face crops<br/>in a row?"}
    FZ -- yes --> X1["replay_suspected<br/>(decision, counted)"]
    FZ -- no --> CH{"Challenge issued?"}
    CH -- yes --> T{"Turn(s) done and<br/>2 good frontal frames after?"}
    T -- "not yet" --> PA["Challenge step + arrow<br/>back to the browser"]
    T -- "over 120 frames" --> X2["challenge_failed<br/>(decision, counted)"]
    T -- yes --> Q4
    CH -- no --> Q4{"Enough good frames,<br/>≥60% live,<br/>mean liveness OK?"}
    Q4 -- "not yet" --> P["Progress + hint<br/>back to the browser"]
    Q4 -- yes --> NEED{"Challenge needed now?<br/>registration · maximum level ·<br/>mean liveness < threshold + 0.20"}
    NEED -- yes --> ISS["Issue challenge<br/>1 random turn, 2 opposite turns at maximum"]
    ISS --> PA
    NEED -- no --> DEC["Decision<br/>(one frame claims it)"]
```

- The signed head turn and the fingerprint are recorded for frames refused as `head_turned` too, so a turn beyond
  the quality limit still counts for the challenge.
- Once a challenge is issued it stays for the rest of the capture. The decision still needs the passive rule
  (enough good frames, ≥ 60% live, mean liveness) on the latest window.
- Challenge thresholds (config): turned at |yaw| ≥ 0.22 (`challenge_turn`), back to frontal at |yaw| ≤ 0.12
  (`challenge_frontal`), then 2 good frames (`challenge_frames_after`). `active_liveness` = `off`, `adaptive`
  (default) or `always`.
- Virtual cameras are refused before any frame, at capture start (see 4.2).

## 4. Flows

### 4.1 Sign up

```mermaid
sequenceDiagram
    actor U as Person
    participant B as Browser
    participant S as app.py (FastAPI)
    participant A as accounts.py
    participant DB as store.py (SQLite or PostgreSQL)
    U->>B: user name + password (twice)
    B->>S: POST /api/signup
    S->>S: Host · Origin · size · rate limit (auth group)
    S->>A: signup()
    A->>A: password rules (≥10 chars, not the user name)
    A->>DB: create_user(name, scrypt hash)
    alt name taken
        DB-->>A: false
        A-->>B: "That user name is taken."
    else created
        A->>DB: create_session() · audit(sign_up)
        S-->>B: 200 + Set-Cookie auvora_sid (HttpOnly, SameSite=Strict, Secure in production)
        B->>S: GET /api/me
        S-->>B: profile (no looks yet)
        B-->>U: Profile page: "Set up Face ID"
    end
```

### 4.2 Register a look (automatic capture with head-turn challenge)

```mermaid
sequenceDiagram
    actor U as Person
    participant B as Browser
    participant S as app.py (FastAPI)
    participant C as capture.py
    participant K as Capture store (memory or Valkey)
    participant P as pipeline.py
    participant DB as store.py
    U->>B: Profile → Add a look → choose "Mask / covered"
    B->>B: camera already warm (pre-started)
    B->>S: POST /api/capture/start {purpose: enroll, variant, camera_label}
    S->>S: session required · limit 3 looks · unique name
    S->>C: start()
    alt camera_label names virtual-camera software
        C-->>B: ok false · virtual_camera (no capture opened)
    else real camera
        C->>K: create (60 s TTL, bound to the signed-in user)
        S-->>B: capture_id, need = 5
    end
    loop up to 3 frames in flight
        B->>S: POST /api/capture/frame (640 px JPEG)
        S->>C: frame()
        C->>P: analyse_frame (detect · quality · liveness · embed · yaw · fingerprint)
        C->>K: append record
        C->>C: 3 identical face crops? then replay_suspected
        C-->>B: progress, hint
    end
    C->>K: passive window ready · registration always gets a challenge
    C-->>B: challenge {steps, steps_done, direction, phase} + hint
    B-->>U: arrow: "Turn your head slowly to the left"
    U->>B: turns, then looks straight
    loop frames until the turn and 2 frontal frames are seen
        B->>S: POST /api/capture/frame
        C-->>B: challenge progress (phase turn, return or settle)
    end
    C->>K: claim decision (exactly one frame wins)
    C->>P: add_variant(analysis)
    P->>P: same person in all frames?
    P->>P: matches the account's existing looks? (anti-takeover)
    P->>P: does NOT match any other account? (duplicate check)
    P->>DB: add_variant (AES-256-GCM, bound to account + look)
    C-->>B: done · ok
    B-->>U: green check · "Look added"
```

### 4.3 Face ID sign in (no user name)

```mermaid
sequenceDiagram
    actor U as Person
    participant B as Browser
    participant S as app.py (FastAPI)
    participant C as capture.py
    participant K as Capture store (memory or Valkey)
    participant P as pipeline.py
    participant A as accounts.py
    participant DB as store.py
    U->>B: click "Face ID"
    par
        B->>S: POST /api/capture/start {purpose: login, camera_label}
    and
        B->>B: camera (already warm) · ring sweeps in
    end
    S->>C: start() · virtual-camera check
    C->>K: create (60 s TTL)
    S-->>B: capture_id, need = 3
    loop 3 frames in flight, analysed in parallel (any worker)
        B->>S: POST /api/capture/frame
        S->>C: frame() → analyse_frame · append to K
        C-->>B: progress (ticks fill in a wave)
    end
    opt passive liveness borderline, or level maximum
        C-->>B: challenge (1 turn, or 2 opposite turns at maximum) · arrow
        U->>B: turns head and back
    end
    C->>K: claim · first ready frame decides · others get "finalizing"
    C->>A: login_face(analysis)
    A->>P: identify(analysis)
    P->>P: Face ID paused? accounts ≤ 100?
    P->>P: spoof, replay or challenge failure? same person? probe = mean vector
    P->>DB: all looks of all accounts
    P->>P: best account ≥ threshold(n accounts)?<br/>beats runner-up by 0.05? account not locked?
    alt recognised
        P-->>A: user_id, score
        A->>DB: create_session · audit(sign_in: face)
        S-->>B: done · ok + Set-Cookie
        B-->>U: green check · "Welcome back, name" → app
    else not recognised / ambiguous / spoof
        P->>DB: record failure (Face ID bucket)
        S-->>B: done · message (no score, no account name)
        B-->>U: shake · "Try again" · "Use password instead"
    end
```

### 4.4 Password sign in, sign out, session check

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as app.py (FastAPI)
    participant A as accounts.py
    participant DB as store.py
    B->>S: POST /api/login {user, password}
    S->>S: rate limit (auth group, 20 per minute per IP by default)
    S->>A: login_password()
    A->>A: account locked? (shared with face failures)
    A->>DB: password hash
    A->>A: scrypt verify, constant time<br/>(a dummy hash is used for unknown names)
    alt correct
        A->>DB: clear failures · create_session
        S-->>B: Set-Cookie
    else wrong
        A->>DB: record failure
        S-->>B: "User name or password is incorrect."
    end
    B->>S: GET /api/me (cookie)
    S->>DB: session_user(token hash) · refresh last_seen
    S-->>B: profile, or 401 when expired or idle > 30 min
    B->>S: POST /api/logout
    S->>DB: delete session · audit(sign_out)
    S-->>B: Set-Cookie (cleared)
```

## 5. Capture session lifecycle

```mermaid
stateDiagram-v2
    [*] --> Refused: virtual camera label
    [*] --> Open: POST /api/capture/start
    Open --> Collecting: first frame
    Collecting --> Collecting: frame analysed (progress + hint)
    Collecting --> Challenged: passive ready and challenge needed
    Challenged --> Challenged: follow the arrow
    Challenged --> Deciding: turns done + 2 frontal frames
    Challenged --> Deciding: over 120 frames (challenge_failed)
    Collecting --> Deciding: window ready (one frame claims it)
    Collecting --> Deciding: 3 identical crops (replay_suspected)
    Deciding --> Done: result (ok or refused)
    Collecting --> Expired: 60 s TTL
    Challenged --> Expired: 60 s TTL
    Collecting --> TimedOut: 200 frames without success
    Refused --> [*]
    Done --> [*]: removed (single use)
    Expired --> [*]
    TimedOut --> [*]
    note right of Deciding
        other in-flight frames receive
        "finalizing": true and stop
    end note
```

- The capture state (meta, records, challenge, claim flag) lives in a capture store. `MemoryCaptureStore` keeps it
  in the process (at most 64 captures). `RedisCaptureStore` keeps it in Valkey or Redis, AES-256-GCM encrypted
  with a key derived from the store key (HKDF-SHA256), with the same TTL.
- `claim` is an atomic set-if-absent, so exactly one frame, on any worker, makes the decision.
- The web client also gives up after 40 seconds on its side.

## 6. Decision logic

```mermaid
flowchart TD
    ST["POST /api/capture/start"] --> VC{"camera_label names<br/>virtual-camera software?"}
    VC -- yes --> X0["virtual_camera · no capture · not counted"]
    VC -- no --> A["Analysed frames of a capture"]
    A --> S0{"3 identical face crops in a row?<br/>challenge not done in 120 frames?"}
    S0 -- yes --> X9["replay_suspected / challenge_failed<br/>counts as a failure"]
    S0 -- no --> S1{"Spoof?<br/>mean liveness < level<br/>or < 60% frames live"}
    S1 -- yes --> X1["liveness_failed · counts as a failure"]
    S1 -- no --> S2{"≥ 3 usable frames?"}
    S2 -- no --> X2["main quality reason · not a failure"]
    S2 -- yes --> S3{"All frames the same person?<br/>pairwise cosine ≥ 0.3522"}
    S3 -- no --> X3["inconsistent_frames · counts as a failure"]
    S3 -- yes --> PR["probe = mean of the frame vectors"]
    PR --> M{"Mode"}
    M -- "Face ID (1:N)" --> N1{"Face ID paused?<br/>more than 100 accounts?"}
    N1 -- yes --> X4["identify_unavailable"]
    N1 -- no --> N2["score each account =<br/>best cosine over its looks"]
    N2 --> N3{"best ≥ T(n)<br/>0.52 ≤10 · 0.60 ≤50 · 0.63 ≤100"}
    N3 -- no --> X5["not_recognised · Face ID failure"]
    N3 -- yes --> N4{"best − runner-up ≥ 0.05?"}
    N4 -- no --> X6["ambiguous · Face ID failure"]
    N4 -- yes --> N5{"account locked?"}
    N5 -- yes --> X7["locked_out"]
    N5 -- no --> OK["match → session"]
    M -- "with user name (1:1)<br/>library / CLI" --> V1{"account locked?"}
    V1 -- yes --> X7
    V1 -- no --> V2{"best look ≥ level threshold<br/>high = 0.4366"}
    V2 -- no --> X8["no_match · account failure"]
    V2 -- yes --> OK
```

"Counts as a failure" means the problem is in `COUNTED_PROBLEMS` (`pipeline.py`): `liveness_failed`,
`inconsistent_frames`, `replay_suspected` and `challenge_failed`. In Face ID (1:N) it is recorded in the Face ID
bucket, because the account is not known; with a user name (1:1) it is recorded against the account. Failures
during a look registration are refused but not counted.

| Lockout | Trigger | Effect |
|---|---|---|
| Account | 5 failures in 15 min: wrong password, or a 1:1 face check that ends in `no_match` or a counted problem | account locked for 30 min |
| Face ID | 10 failed Face ID attempts in 15 min, from anyone: `not_recognised`, `ambiguous` or a counted problem | Face ID paused for 15 min; password sign-in still works |
| Success | any successful sign-in | clears that account's failures |
| Rate limit | per client IP and minute: `auth` 20, `frames` 1200, `other` 300 (`EYEAUTH_RATE_LIMITS`) | 429 `rate_limited` until the next minute |

Security levels (`config.py`): 1:1 threshold and liveness threshold are standard 0.3522 / 0.50, high (default)
0.4366 / 0.60 and maximum 0.5085 / 0.70. At the maximum level every capture gets a head-turn challenge with two
opposite turns. Measured error rates are in [authentication.md](authentication.md#security-levels).

## 7. Data model

The same tables are used on SQLite and PostgreSQL (`REAL` columns are `DOUBLE PRECISION` on PostgreSQL).

```mermaid
erDiagram
    USERS ||--o{ VARIANTS : "has up to 3 looks"
    USERS ||--o{ SESSIONS : "signed in as"
    USERS ||--o{ ATTEMPTS : "failed attempts"
    USERS ||--o{ AUDIT : "events"
    USERS {
        text user_id PK
        real created_at
        text pw_hash "scrypt, nullable"
    }
    VARIANTS {
        text user_id PK
        text name PK "Natural, Glasses, Mask / covered, ..."
        int n_vectors
        blob blob "nonce + AES-256-GCM(vectors), AAD = user + look"
        real created_at
    }
    SESSIONS {
        text token_hash PK "SHA-256 of the cookie token"
        text user_id
        real created
        real last_seen
        real expires
    }
    ATTEMPTS {
        text user_id "or the Face ID bucket"
        real ts
    }
    AUDIT {
        real ts
        text user_id
        text action
        text result
        text reason
        real score
    }
```

- No table stores photos.
- `step_up` (single-use tokens for the Python library) has the same hashed-token design as sessions.

Short-lived state in Valkey/Redis (production only; in memory locally):

| Key | Content | Lifetime |
|---|---|---|
| `eyeauth:cap:<id>:m` | purpose, user, look name | capture TTL (60 s) |
| `eyeauth:cap:<id>:r` | analysed frame records: liveness, reason, head turn, fingerprint, eye vector | capture TTL |
| `eyeauth:cap:<id>:x` | the issued challenge | capture TTL |
| `eyeauth:cap:<id>:c` | decision claim flag | capture TTL |
| `eyeauth:rl:<group>:<ip>:<minute>` | request counter | 120 s |

Capture values are AES-256-GCM encrypted. No frames are stored. The Valkey service in `deploy/docker-compose.yml`
runs without persistence.

## 8. Security boundaries

```mermaid
flowchart LR
    subgraph untrusted["Untrusted"]
        br["Browser input<br/>frames · names · passwords · camera label"]
        other["Other websites<br/>DNS rebinding · CSRF"]
        inj["Injected or replayed frames<br/>virtual cameras · still images"]
    end
    subgraph proxyzone["Edge · Caddy (production)"]
        tls["HTTPS · request body ≤ 16 MB<br/>/metrics hidden"]
    end
    subgraph boundary["HTTP boundary · app.py"]
        g0["Origin must match on POST<br/>request body ≤ 16 MB"]
        g1["Rate limit per IP<br/>auth · frames · other"]
        g2["Host must be in EYEAUTH_ALLOWED_HOSTS"]
        g3["JSON object only · frame ≤ 3 MB<br/>security headers · CSP"]
        g4["Session cookie required<br/>for profile and face changes"]
    end
    subgraph trusted["Trusted process"]
        logic["Decisions recomputed server-side<br/>(client progress never trusted)"]
        asp["Anti-spoofing<br/>liveness · challenge · frozen frames"]
        mem["Frames in memory only"]
    end
    subgraph rest["At rest"]
        db[("SQLite 0600 or PostgreSQL<br/>AES-256-GCM looks · hashed tokens · scrypt")]
        kv[("Valkey/Redis<br/>AES-256-GCM capture state · counters")]
        k["Keys 0600 or environment<br/>files refused if readable by others"]
        m["Encrypted model<br/>SHA-256 integrity check"]
    end
    br --> tls --> g0 --> g1 --> g2 --> g3 --> g4 --> logic
    other -. "CSRF blocked" .-> g0
    other -. "DNS rebinding blocked" .-> g2
    inj -. "checked" .-> asp
    logic --> asp
    logic --> mem
    logic --> db
    logic --> kv
    db -.-> k
    kv -.-> k
    logic -.-> m
```

| Threat | Mitigation | Not covered |
|---|---|---|
| Printed photo, phone or screen replay | passive liveness on every frame; sliding-window rule; head-turn challenge when liveness is borderline, on every registration and at maximum level | skilled video replay or deep-fake video that follows the instruction, 3D masks |
| Still image injected as a video stream | 3 byte-identical face crops in a row end the capture as `replay_suspected` | injected streams that add noise or motion |
| Virtual camera software | capture refused when the browser's camera label matches a known virtual camera (`virtual_camera`) | the label comes from the client; a modified client or a renamed driver bypasses it |
| Someone else's face added to your account | session required; a new look must match your existing looks; head-turn challenge | an attacker who already has your unlocked session |
| Two accounts for one face | duplicate check at registration | — |
| Brute-forcing faces against all accounts | Face ID global pause; account lockouts; rate limits per IP; failed Face ID reveals nothing | slow attempts from many IP addresses stay under the per-IP limits (the global pause still applies) |
| Stolen database or cache | looks and capture state encrypted (AES-256-GCM); scrypt passwords; hashed tokens | a stolen database together with the store key |
| Tampered model | SHA-256 check (`EYEAUTH_MODEL_SHA256`) | — |
| Plain-text traffic in production | Caddy HTTPS; HSTS and Secure cookies when a non-local host is allowed | — |

## 9. The eye-band model

```mermaid
flowchart LR
    I["Eye band<br/>112×112×3, values −1…1"] --> ST["Stem<br/>3×3 conv · BN · PReLU<br/>64 ch · 112²"]
    ST --> S1["Stage 1<br/>3 IR blocks · 64 ch · 56²"]
    S1 --> S2["Stage 2<br/>4 IR blocks · 128 ch · 28²"]
    S2 --> S3["Stage 3<br/>14 IR blocks · 256 ch · 14²"]
    S3 --> S4["Stage 4<br/>3 IR blocks · 512 ch · 7²"]
    S4 --> O["Output layer<br/>BN · dropout · flatten 25,088 · FC → 512 · BN"]
    O --> AD["Residual adapter<br/>LN · 512→1024 GELU · 1024→512 · + skip"]
    AD --> N["L2 normalise<br/>(band + mirror averaged)"]
    N --> E(["512-number identity vector"])

    classDef init fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef tuned fill:#ecfeff,stroke:#0891b2,color:#083344
    classDef new fill:#ecfdf5,stroke:#059669,color:#064e3b
    class ST,S1,S2,S3 init
    class S4,O tuned
    class AD new
```

| Colour | Layers | Parameters | Origin |
|---|---|---|---|
| indigo | stem, stages 1-3 | 17.6 M | initialised from AdaFace IR-50 ([notes](https://github.com/utkarshverma439/EyeAuth/blob/main/README.md#notes-on-pretrained-components)) |
| cyan | stage 4, output layer | 25.9 M | initialised from AdaFace IR-50, **fine-tuned in this project** |
| green | residual adapter | 1.05 M | **new, trained in this project** |

IR block: *BN → 3×3 conv → BN → PReLU → 3×3 conv (stride 2 on the first block of a stage) → BN*, plus a shortcut
(identity, or 1×1 conv + BN when the shape changes).

## 10. Offline training and release pipeline

```mermaid
flowchart TD
    D1["download.py<br/>weights · CelebA shards · LFW + pairs.txt (SHA-256)"] --> D2["prep.py<br/>SCRFD detect · 5-point align<br/>160×160 crops + landmarks"]
    D2 --> D3["teacher_cache.py<br/>teacher embeddings of full faces<br/>(band + mirror)"]
    D3 --> T1["train.py stage 1<br/>adapter · 4 epochs · lr 1e-3<br/>distillation + 0.1·ArcFace"]
    T1 --> T2["train.py stage 2<br/>+ stage 4 + output layer<br/>3 epochs · lr 2e-4 / 1e-5"]
    T2 --> EV["evaluate.py<br/>CelebA test (person-disjoint) · LFW 10-fold"]
    EV --> C1["calibrate_policy.py<br/>1:1 thresholds per level"]
    EV --> C2["calibrate_identification.py<br/>1:N thresholds per number of accounts"]
    C1 --> CFG["config.py"]
    C2 --> CFG
    T2 --> EX["export_onnx.py<br/>ONNX opset 17 · parity check"]
    EX --> ENC["inference.py encrypt<br/>AES-256-GCM model file"]
    ENC --> RUN["models/ (runtime)"]
    CFG --> RUN
```

Augmentation in training covers:
- band height and landmark jitter;
- brightness, contrast, gamma and colour cast;
- greyscale, low resolution, defocus and motion blur;
- sensor noise and JPEG quality 20-90;
- occlusion inside the band and mirroring.

## 11. Runtime and deployment

### Local

`python -m eyeauth.auth.web` (see `eyeauth/auth/web/__main__.py`) runs uvicorn with the `create_app` factory on
127.0.0.1:8765, one worker, no access log. It uses SQLite and keeps captures and rate limits in memory.

```mermaid
flowchart LR
    subgraph proc["uvicorn worker · create_app()"]
        mw["Middleware<br/>guard (Origin · size · rate limit · headers)<br/>TrustedHost"]
        tp["Thread pool<br/>POST handlers run off the event loop"]
        lk["App lock: account changes<br/>and final decisions"]
        par["Frame analysis in parallel<br/>(up to 3 per capture)"]
        ml["Detector + eye network: fastest provider<br/>Liveness: CPU"]
        warm["Warm-up at start"]
    end
    mw --> tp
    tp --> lk
    tp --> par --> ml
    warm --> ml
```

The app lock is per process. Across processes, the capture store's `claim` makes sure one frame decides, and the
database holds accounts, sessions and lockouts.

### Production (Docker)

`deploy/docker-compose.yml` runs the stack described in [deploy/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/deploy/README.md):

```mermaid
flowchart LR
    user(["Browser"]) -- "HTTPS 443" --> caddy["Caddy 2.11<br/>Let's Encrypt · body ≤ 16 MB<br/>least_conn · health check /healthz<br/>/metrics answered 404"]
    subgraph internal["Internal network · no published ports"]
        caddy --> a1["app container<br/>uvicorn · WORKERS processes<br/>port 8000"]
        caddy --> a2["app container"]
        a1 --> pg[("PostgreSQL 19<br/>accounts · sessions · lockouts<br/>encrypted looks · audit")]
        a2 --> pg
        a1 --> vk[("Valkey 9<br/>captures (encrypted, 60 s)<br/>rate limits · no persistence")]
        a2 --> vk
    end
    models[["Models folder<br/>mounted read-only at /models"]] -.-> a1
    models -.-> a2
```

- The `Dockerfile` builds a CPU image with the `server` extra (FastAPI, uvicorn, redis, psycopg, prometheus-client).
  It runs as a non-root user; models and keys are not in the image.
- The compose file runs the app read-only, with `no-new-privileges` and all capabilities dropped. Scale with
  `--scale app=N` and `WORKERS`.
- Keys come from the environment (`EYEAUTH_STORE_KEY`, `EYEAUTH_MODEL_KEY`, `EYEAUTH_MODEL_SHA256`).
- uvicorn runs with `--proxy-headers`, so rate limits use the client IP forwarded by Caddy.

**Health and metrics:**

| Path | Answer |
|---|---|
| `/healthz` | `{"ok": true}` while the process is alive |
| `/readyz` | checks `models`, `database` and, with Valkey/Redis, `redis`; 200 when all pass, 503 otherwise |
| `/metrics` | Prometheus text, only when `EYEAUTH_METRICS=1`: `eyeauth_requests_total` (route, status), `eyeauth_decisions_total` (purpose, reason), `eyeauth_request_seconds` (route) |

**Configuration:**

| Item | Location / setting |
|---|---|
| database | SQLite `.cache/eyeauth.db` by default; `EYEAUTH_DATABASE_URL` (a `postgresql://` URL or a SQLite path) or `EYEAUTH_DB` |
| capture state and rate limits | in memory, or Valkey/Redis with `EYEAUTH_REDIS_URL` (needed for more than one worker) |
| allowed hosts | `EYEAUTH_ALLOWED_HOSTS`, comma-separated (default `127.0.0.1,localhost`) |
| secure cookie and HSTS | `EYEAUTH_COOKIE_SECURE`; on by default unless every allowed host is local |
| rate limits | `EYEAUTH_RATE_LIMITS`, default `auth=20,frames=1200,other=300` requests per minute per client IP |
| metrics | `EYEAUTH_METRICS=1` |
| ONNX Runtime threads | `EYEAUTH_THREADS` per worker (default 4) |
| store key | `.cache/keys/store.key` (`EYEAUTH_STORE_KEY_FILE`) created by `python -m eyeauth.auth init`, or `EYEAUTH_STORE_KEY` (hex) |
| model and key | `models/eyeband_ir50_v0.1.onnx(.enc)`, `.cache/keys/model.key` (`EYEAUTH_MODEL`, `EYEAUTH_MODEL_KEY`, `EYEAUTH_MODEL_KEY_FILE`, `EYEAUTH_MODEL_SHA256`) |
| liveness models | `models/liveness/*.onnx` (`EYEAUTH_LIVENESS_DIR`) |
| detector | `~/.insightface/models/buffalo_l/det_10g.onnx` (`INSIGHTFACE_ROOT`) |
| security level | `--level` or `EYEAUTH_LEVEL` = `standard` · `high` · `maximum` |
| accelerator | detector and eye network use the first available of CUDA, Core ML, DirectML, then CPU; `EYEAUTH_ACCEL=cpu` forces the CPU; liveness always runs on the CPU; the Docker image is CPU-only |

**Timings (Apple silicon, 640 × 480 frames, local):**
- detection 20 ms;
- liveness 6 ms;
- eye network 12 ms;
- whole frame 40-50 ms;
- Face ID sign-in: median 196 ms from start to signed in, when no head-turn challenge is asked.

## 12. HTTP API

| Method and path | Auth | Purpose |
|---|---|---|
| `GET /api/config` | – | security level, thresholds, Face ID availability, frames needed, `active_liveness` |
| `POST /api/signup` | – | create account + session |
| `POST /api/login` | – | password sign-in + session |
| `POST /api/capture/start` | session for `enroll` | open a streaming capture (`login` or `enroll`) |
| `POST /api/capture/frame` | session for `enroll` | send one frame; returns progress, a challenge step or the final result (+ session on Face ID) |
| `POST /api/logout` | session | end the session |
| `GET /api/me` | session | profile: name, looks, password set |
| `POST /api/face/remove` | session | remove a look |
| `POST /api/password` | session | set or change the password |
| `POST /api/account/delete` | session + password | delete the account and all data |
| `GET /healthz` | – | liveness probe |
| `GET /readyz` | – | readiness probe (models, database, Redis) |
| `GET /metrics` | – (internal network) | Prometheus metrics, only with `EYEAUTH_METRICS=1` |
| `GET /`, `/app.js`, `/styles.css`, brand images | – | static web app |

**Capture start.** Body: `{"purpose": "login" | "enroll", "variant": "<look name>" (enroll only), "camera_label":
"<MediaStreamTrack label>"}`. Answer: `{"ok": true, "capture_id", "need"}`, or `{"ok": false, "reason", "message"}`
(for example `virtual_camera`, or a look limit or name problem).

**Capture frame.** Body: `{"capture_id", "frame": "data:image/jpeg;base64,…"}`. Answers:

| State | Fields |
|---|---|
| collecting | `done: false`, `progress` (0-1), `hint`, `reason`, `face`, `live` |
| challenge | as above plus `challenge: {steps, steps_done, direction ("left" or "right", from the person's view), phase ("turn", "return" or "settle")}`; `hint` holds the instruction |
| another frame is deciding | `done: false`, `finalizing: true` |
| decided | `done: true`, `ok`, `reason`, `message`, and on success the session cookie (Face ID) |

Error answers: 400 (bad request or foreign Host), 401 `signed_out`, 403 cross-origin, 413 too large, 429
`rate_limited`, 500 generic error. Every answer carries `Cache-Control: no-store`, CSP, `X-Frame-Options: DENY`,
`nosniff`, `Referrer-Policy: no-referrer` and a `Permissions-Policy` that allows only the camera; HSTS is added
when secure cookies are on.

Reason codes and their messages are listed in [`eyeauth/auth/reasons.py`](https://github.com/utkarshverma439/EyeAuth/blob/main/eyeauth/auth/reasons.py). The full rules
are in [authentication.md](authentication.md).
