# Deploying Auvora EyeAuth

This folder runs EyeAuth as a multi-user web service:
- an **HTTPS reverse proxy** (Caddy, automatic Let's Encrypt certificates);
- several **stateless app workers** (FastAPI + uvicorn);
- **PostgreSQL** for accounts, sessions, lockouts and encrypted face templates;
- **Valkey** (BSD-licensed, Redis-compatible) for in-flight captures and rate limits.

```mermaid
flowchart LR
    user(["Browser"]) -- "HTTPS 443" --> caddy["Caddy<br/>TLS · load balancing"]
    subgraph internal["Private network (no published ports)"]
        caddy --> app1["app worker"]
        caddy --> app2["app worker"]
        caddy --> app3["app worker"]
        app1 & app2 & app3 --> pg[("PostgreSQL<br/>accounts · sessions · lockouts<br/>AES-256-GCM templates")]
        app1 & app2 & app3 --> rd[("Valkey (Redis-compatible)<br/>captures (encrypted, 60 s) · rate limits")]
    end
    models[["/models (read-only)<br/>eye model (encrypted) · liveness · detector"]] -.-> app1 & app2 & app3
```

> **Free hosting:** to run this stack on an Oracle Cloud Always Free ARM VM with one script, see
> [oracle/README.md](oracle/README.md).

> **Before a public launch, read the [production checklist](#production-checklist).** Version 1.0.0 means a stable
> API, configuration and schema; it is not a security certification. Running it for real people still needs a model
> you hold the rights to, liveness testing on your cameras, legal review and an independent security review.

## 1. Prepare the host

- Linux with Docker Engine 24+ and the compose plugin.
- A DNS name pointing at the host, with ports 80 and 443 open.
- **CPU:** 4 vCPU or more per 2 workers. **RAM:** about 1.5 GB per worker; each worker loads its own models.
- A models folder, for example `/srv/eyeauth/models`:

```
/srv/eyeauth/models/
  eyeband_ir50_v0.1.onnx.enc                 # your eye-band model, encrypted (the image expects this name)
  liveness/2.7_80x80_MiniFASNetV2.onnx
  liveness/4_0_0_80x80_MiniFASNetV1SE.onnx
  insightface/models/buffalo_l/det_10g.onnx  # face detector
```

Model files are never baked into the image; they are mounted read-only. No model files are distributed with
EyeAuth: see [models/README.md](../models/README.md) for where they come from, and check each file's licence before
using it for anything other than research ([THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

## 2. Configure

```bash
cp deploy/.env.example deploy/.env
python -c "import os; print(os.urandom(32).hex())"   # run once each for EYEAUTH_STORE_KEY, POSTGRES_PASSWORD, REDIS_PASSWORD
python -m eyeauth.inference encrypt eyeband_ir50_v0.1.onnx /srv/eyeauth/models/eyeband_ir50_v0.1.onnx.enc
                                                      # prints EYEAUTH_MODEL_KEY
shasum -a 256 eyeband_ir50_v0.1.onnx                  # EYEAUTH_MODEL_SHA256 (hash of the plain ONNX file)
```

The `encrypt` command needs EyeAuth installed on the machine where you run it (`pip install -e ".[crypto]"`).

| Variable | Meaning |
|---|---|
| `EYEAUTH_DOMAIN` | public host name; Caddy obtains its certificate, and the compose file sets `EYEAUTH_ALLOWED_HOSTS` to it, so the app accepts only this Host. The container health check sends the first `EYEAUTH_ALLOWED_HOSTS` entry as its Host header, so that entry must be a plain host name, not a wildcard |
| `EYEAUTH_MODELS_DIR` | models folder on the host, mounted read-only at `/models` |
| `EYEAUTH_STORE_KEY` | encrypts face templates in PostgreSQL and capture state in Valkey. **Back it up**: losing it makes every template unreadable |
| `EYEAUTH_MODEL_KEY`, `EYEAUTH_MODEL_SHA256` | decrypts the model in memory; the hash refuses a tampered model |
| `EYEAUTH_LEVEL` | `standard`, `high` (default) or `maximum` |
| `WORKERS` | uvicorn workers per container |
| `POSTGRES_PASSWORD`, `REDIS_PASSWORD` | database and cache passwords |

For production, inject the keys from a secrets manager (AWS Secrets Manager, GCP Secret Manager, Vault, Doppler…)
into the environment rather than keeping them in a file on the host.

## 3. Run

```bash
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build --scale app=3
docker compose -f deploy/docker-compose.yml --env-file deploy/.env ps
curl https://auth.example.com/healthz                 # your EYEAUTH_DOMAIN
```

**Endpoints:**
- `/healthz`: the process is alive;
- `/readyz`: models loaded, database and Valkey reachable; returns 503 otherwise;
- `/metrics`: Prometheus metrics. Caddy hides it from the internet; scrape it on the internal network.

## 4. Scale

- **More traffic.** Raise `--scale app=N` or `WORKERS`. Workers are stateless: any worker can continue any capture,
  because capture state is in Valkey, and exactly one worker makes each decision.
- **Bigger databases.** PostgreSQL holds very little per person: a few kilobytes of encrypted vectors per face look.
- **Face ID at scale.** Face ID without a user name compares against every account. It is calibrated only up to 100
  accounts and switches itself off above that. For large user bases, sign people in with a user name or password
  and use the face as a one-to-one check.
- **Speed.** Detection, liveness and the eye-band network run on the CPU in this image. With an NVIDIA GPU, install
  `onnxruntime-gpu` in a CUDA base image; EyeAuth then uses the CUDA provider for detection and the eye-band network
  (liveness stays on the CPU; `EYEAUTH_ACCEL=cpu` forces the CPU). Before trusting the thresholds, check that the
  GPU embeddings match the CPU ones on the same frames (cosine close to 1).

## 5. Operate

- **Backups.** Back up PostgreSQL (`pg_dump` or managed backups) **and** the store key, separately. Valkey holds
  only short-lived capture state and rate-limit counters, runs without persistence and needs no backup.
- **Upgrades.** Update the source and run the `up -d --build` command above again. The schema is created and
  extended automatically.
- **PostgreSQL major versions** (for example 19 → 20) cannot open each other's data folder. Before changing the
  `postgres` image's major version, dump the database (`pg_dump`), start the new version on an empty volume and
  restore, or use `pg_upgrade`. Minor updates (19.0 → 19.1) need nothing.
- **Changing the eye model.** Re-calibrate (`scripts/calibrate_policy.py` and
  `scripts/calibrate_identification.py`, see [docs/training.md](../docs/training.md)), and have every user register
  again: vectors from different models are not comparable.
- **Logs.** The app never logs request bodies or frames. The audit table records sign-ins, changes and lockouts
  without images or vectors.

## Production checklist

| Area | Item | Status in 1.0.0 |
|---|---|---|
| Model and data | model trained on data you hold rights and consent for; licences reviewed | **your action**: the reference model (not distributed) is research-only and non-commercial |
| Accuracy | evaluated on your real cameras, with masks, and per demographic group; thresholds re-calibrated | **your action** |
| Anti-spoofing | passive liveness, adaptive head-turn challenge, frozen-frame detection, virtual-camera blocking | implemented |
| Anti-spoofing | independent presentation-attack testing (ISO/IEC 30107-3) | **your action** |
| Transport | HTTPS, HSTS, secure cookies, Host and Origin checks, CSP | implemented |
| Abuse | rate limits per IP; per-account and global Face ID lockouts | implemented |
| Secrets | keys from a secrets manager; key rotation procedure | **your action** (environment variables supported) |
| Data protection | consent screens, privacy notice, retention policy, DPIA, deletion on request | deletion implemented; the rest is **your action** |
| Recovery | account recovery without the face (verified e-mail or support process) | **your action** |
| Assurance | penetration test, threat-model review, monitoring and alerting on `/metrics` | **your action** |
