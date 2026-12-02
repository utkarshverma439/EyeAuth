## What and why

## How it was tested
- [ ] `python -m pytest` passes (backend changes: also with `EYEAUTH_TEST_PG_URL` / `EYEAUTH_TEST_REDIS_URL` set)
- [ ] `ruff check .` passes
- [ ] if preprocessing changed: thresholds re-calibrated with `eyeauth.evaluate` and docs updated

## Checklist
- [ ] No photos, embeddings, datasets, model weights (`.onnx`, `.enc`, `.pt`, `.safetensors`) or keys added
- [ ] New source files carry the Apache 2.0 header
- [ ] Any third-party code is compatible, keeps its notice, and is listed in `THIRD_PARTY_NOTICES.md` / `NOTICE`
- [ ] Accuracy or security claims are backed by a reproducible run
