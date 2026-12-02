# Models

**No model weights are distributed with this repository.**

| Model | Status | Why |
|---|---|---|
| `eyeband_ir50_v0.1` (eye-band student, AdaFace IR-50 + residual adapter) | not distributed | derived from AdaFace WebFace4M weights (dataset terms: non-commercial research) and trained on CelebA (non-commercial; derived data may not be exploited commercially or redistributed) |
| InsightFace `buffalo_l` (detector used for landmarks) | not distributed | InsightFace models are for non-commercial research only; the `insightface` package downloads them to `~/.insightface` under those terms |
| MiniFASNet liveness (`models/liveness/2.7_80x80_MiniFASNetV2.onnx`, `4_0_0_80x80_MiniFASNetV1SE.onnx`) | not distributed | Apache-2.0 upstream ([Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)); get them from upstream and keep their licence; the SHA-256 of the files used is in `manifest.json`; required by `eyeauth.auth` (fail-closed without them) |
| AdaFace IR-50 WebFace4M, EdgeFace-Base | not distributed | upstream weights; download them yourself with `python -m eyeauth.data.download` and accept their terms |

Encrypting a model does not change its licence. Encrypted copies of restricted weights are not distributed
either.

## Using a model you are entitled to use

1. Train your own (see [docs/training.md](../docs/training.md); `scripts/run_all.sh` runs the full comparison) and
   export it with `python -m eyeauth.export_onnx --run <run_name> --out models/eyeband_ir50_v0.1.onnx`, or obtain
   one through a channel that has verified redistribution rights. Re-calibrate the thresholds for any model other
   than the reference one (see [docs/training.md](../docs/training.md#6-calibrate-the-sign-in-thresholds)).
2. Put the file at `models/eyeband_ir50_v0.1.onnx` (or `.onnx.enc`), or point `EYEAUTH_MODEL` at it.
3. Verify its integrity before use. Set `EYEAUTH_MODEL_SHA256` to the expected hash of the plain ONNX file
   (`manifest.json` lists the reference model's hash); `EyeBand` refuses a file whose plain ONNX bytes do not match.
4. To encrypt a file, run `python -m eyeauth.inference encrypt <model.onnx> <model.onnx.enc>`; it prints a new key.
   Give the key as `EYEAUTH_MODEL_KEY` (64 hex characters), `EYEAUTH_MODEL_KEY_FILE`, or `.cache/keys/model.key`
   (`chmod 600`). Keep keys out of Git, logs and images.

Everything in this folder except this README and `manifest.json` is git-ignored.

## Commercially usable models

A commercially usable model needs a full retrain in which every input has commercial rights:
- starting weights with a commercial licence (or trained from scratch);
- face images you hold rights and consent for;
- a landmark detector with a commercial licence (or a commercial licence for InsightFace models).

The code in this repository can do that retrain; only the inputs must change.
