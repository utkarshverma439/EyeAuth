# Contributing to EyeAuth

Thank you for helping. Please read the [Code of Conduct](CODE_OF_CONDUCT.md) first.

## Ground rules

- **No biometric data.** Do not commit, attach or paste real face or eye photos, embeddings or datasets in issues,
  pull requests or tests. Tests use generated arrays and tiny generated ONNX models.
- **No model weights or keys.** Do not add `.onnx`, `.enc`, `.pt`, `.safetensors` files, encryption keys or
  `.env` files. `.gitignore` blocks most of these; check `git status` before you commit.
- **Respect upstream licences.** Do not copy code from projects with incompatible licences. If you adapt
  third-party code, keep its notice in the file and add it to `THIRD_PARTY_NOTICES.md` and `NOTICE`.
- **No unsupported claims.** Accuracy, speed or security claims in docs must come from a reproducible
  `eyeauth.evaluate` run, with the protocol stated.

## Licensing of contributions

By submitting a contribution you agree it is licensed under the Apache License 2.0 (section 5 of the
[LICENSE](LICENSE)), and that you have the right to submit it. New source files start with the Apache 2.0 header
used in the existing files.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # runtime + pytest, onnx, cryptography, FastAPI, httpx, redis, psycopg
pip install torch                  # tests/test_core.py imports the training data code
python -m pytest                   # 71 tests; 4 skip without PostgreSQL and Valkey/Redis
pip install ruff==0.17.6 && ruff check .   # same version as CI; configuration in ruff.toml
```

The PostgreSQL and Valkey/Redis backend tests run when these variables point at disposable servers (CI does this):

```bash
export EYEAUTH_TEST_PG_URL=postgresql://postgres:secret@127.0.0.1:5432/eyeauth
export EYEAUTH_TEST_REDIS_URL=redis://127.0.0.1:6379/0
```

Optional: `pip install pre-commit && pre-commit install` runs the hooks in `.pre-commit-config.yaml`. After
changing `README.md` or `docs/`, run `python scripts/build_llms_full.py` (CI checks it with `--check`).

## Pull requests

1. Open an issue first for larger changes.
2. Keep changes focused; do not reformat unrelated code.
3. Add or update tests; `python -m pytest` and `ruff check .` must pass.
4. If preprocessing changes (`eyeauth/geometry.py`), keep `eyeauth/inference.py` in sync. `tests/test_inference.py`
   checks that both produce identical pixels. Re-calibrate the thresholds with `eyeauth.evaluate`.
5. Update the README and docs when behaviour changes.
6. Fill in the pull request template, including the licensing checklist.

## Reporting security issues

Do not open public issues for vulnerabilities. See [SECURITY.md](SECURITY.md).
