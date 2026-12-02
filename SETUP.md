# Setup

How to install and run Auvora EyeAuth: on your own computer, as a production server, or on a free Oracle Cloud VM.

## 1. Run it on your computer

Works on macOS, Linux and Windows with Python 3.10 or newer. Uses SQLite and in-memory state.

**1. Get the code and create a virtual environment**

```bash
git clone https://github.com/utkarshverma439/EyeAuth.git
cd EyeAuth
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

**2. Install**

```bash
pip install -e ".[auth]"           # runtime + cryptography, insightface, FastAPI, uvicorn
```

**3. Add the model files** (they are never in Git; see [models/README.md](models/README.md))

```
models/eyeband_ir50_v0.1.onnx            # or the encrypted eyeband_ir50_v0.1.onnx.enc ...
.cache/keys/model.key                    # ... with its key (64 hex characters, chmod 600)
models/liveness/2.7_80x80_MiniFASNetV2.onnx
models/liveness/4_0_0_80x80_MiniFASNetV1SE.onnx
```

The face detector (InsightFace `det_10g`) downloads to `~/.insightface` on first use.

**4. Create the template-store key** (once; back it up, it encrypts every face template)

```bash
python -m eyeauth.auth init        # writes .cache/keys/store.key
```

**5. Start the web app**

```bash
python -m eyeauth.auth.web         # open http://127.0.0.1:8765
```

Options: `--port 9000`, `--level standard|high|maximum`, `--host 0.0.0.0` (only on a trusted network).

**6. Try it**

1. Create an account.
2. Open **Profile → Face ID → Set up Face ID** and look at the camera (it may ask you to turn your head).
3. Sign out, then click **Face ID**.

Next time, only steps 1 (`cd EyeAuth` and activate `.venv`) and 5 are needed.

## 2. Development

```bash
pip install -e ".[dev]" torch      # test dependencies
python -m pytest                   # 71 tests; 4 need PostgreSQL/Valkey and skip without them
pip install ruff==0.17.6 && ruff check .
```

Run the backend tests too:

```bash
docker run -d --rm --name ea-pg -e POSTGRES_PASSWORD=test -e POSTGRES_DB=eyeauth -p 127.0.0.1:55432:5432 postgres:19-alpine
docker run -d --rm --name ea-vk -p 127.0.0.1:56379:6379 valkey/valkey:9-alpine
EYEAUTH_TEST_PG_URL=postgresql://postgres:test@127.0.0.1:55432/eyeauth \
EYEAUTH_TEST_REDIS_URL=redis://127.0.0.1:56379/0 python -m pytest
docker stop ea-pg ea-vk
```

Training a model: [docs/training.md](docs/training.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

## 3. Production server (Docker)

Caddy (automatic HTTPS), several app workers, PostgreSQL 19 and Valkey 9. Needs Docker, a domain name pointing at
the server, and ports 80/443 open.

```bash
git clone -b production https://github.com/utkarshverma439/EyeAuth.git && cd EyeAuth
cp deploy/.env.example deploy/.env       # fill in the domain, keys and passwords
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build --scale app=2
curl https://auth.example.com/readyz     # {"ok": true, ...}
```

Full guide, configuration and production checklist: [deploy/README.md](deploy/README.md).

## 4. Free hosting on Oracle Cloud

The same stack on an Oracle Cloud Always Free ARM VM, set up by one script:

```bash
# on your computer: copy the model files to the VM
bash deploy/oracle/upload-models.sh ubuntu@<vm-ip> -i ~/.ssh/<key>

# on the VM
curl -fsSLO https://raw.githubusercontent.com/utkarshverma439/EyeAuth/production/deploy/oracle/setup.sh
sudo bash setup.sh --domain auth.example.com
```

Step-by-step guide (creating the VM, opening ports, DNS, updates): [deploy/oracle/README.md](deploy/oracle/README.md).

GitHub Pages can host only the documentation site, not the app.

## Branches

| Branch | Use it for |
|---|---|
| `production` | deployments: released, tested code |
| `main` | development: new work and dependency updates land here first |
