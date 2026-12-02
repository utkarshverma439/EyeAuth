# Training and evaluation

Everything large goes under `.cache/` (git-ignored; override with `EYEAUTH_CACHE`). Running these steps
downloads third-party models and datasets. **You** accept their terms (see `THIRD_PARTY_NOTICES.md`); none of
them may be committed to this repository.

## 1. Install

```bash
pip install -e ".[train,dev]"
```

`insightface` downloads its `buffalo_l` pack to `~/.insightface` the first time it runs (non-commercial models).

## 2. Download

```bash
python -m eyeauth.data.download --train-shards 8
```

This fetches:
- AdaFace IR-50 and EdgeFace-Base weights;
- CelebA parquet shards (validation, test, and N training shards) from `flwrlabs/celeba`;
- LFW images from `logasja/lfw`;
- the official LFW `pairs.txt`, checked by SHA-256.

## 3. Detect and align once

```bash
python -m eyeauth.data.prep celeba --det-size 224      # add --parts 3 --part i (i = 0, 1, 2) for 3 parallel workers
python -m eyeauth.data.prep lfw
python -m eyeauth.data.prep eyes                       # optional unlabelled photos (EYEAUTH_EYES_DATASET)
```

## 4. Train

```bash
python -m eyeauth.teacher_cache --teacher adaface
python -m eyeauth.train --name ada_s1 --backbone adaface --teacher adaface --stage 1 --epochs 4 --lr 1e-3
python -m eyeauth.train --name ada_s2 --backbone adaface --teacher adaface --stage 2 --init ada_s1 \
    --epochs 3 --lr 2e-4 --backbone-lr 1e-5
```

Each run logs, every 100 steps, the losses, images per second and memory, and after each epoch the validation
EER. The best epoch is saved to `.cache/runs/<name>/best.pt`.

Memory notes:
- On Apple silicon the GPU (MPS) allocator is capped at 50% of memory (`PYTORCH_MPS_HIGH_WATERMARK_RATIO`), so an
  oversized batch fails with an error instead of swapping.
- A full run used under 1 GB of RAM.
- Long runs pause while the computer sleeps. On macOS, use `caffeinate -i -s <command>`.

`scripts/run_all.sh` runs the full comparison: AdaFace, EdgeFace, the ImageNet baseline and ablations.

## 5. Evaluate and export

```bash
python -m eyeauth.evaluate --model run:ada_s2 --model raw-eyes:adaface --model teacher:adaface
python -m eyeauth.export_onnx --run ada_s2 --out models/eyeband_ir50_v0.1.onnx
```

The evaluation protocol:
- the threshold is chosen on CelebA validation identities;
- it is applied unchanged to CelebA test identities and the official LFW pairs;
- LFW is also reported with the standard 10-fold protocol.

Results go to `reports/` (`results.json` and `results.md`, git-ignored); copy the summary you want to publish into
`docs/results/`.

## 6. Calibrate the sign-in thresholds

The pair-level thresholds above are not the ones used for sign-in. After any change to the model or the
preprocessing, re-calibrate the decision rule and update `eyeauth/auth/config.py`:

```bash
python scripts/calibrate_policy.py --run ada_s2              # 1:1 levels -> docs/results/policy_calibration.json
python scripts/calibrate_identification.py \
    --emb docs/results/policy_calibration.embeddings.npz      # Face ID (1:N) -> docs/results/identification_calibration.json
```

The `.embeddings.npz` file is derived biometric data: it is git-ignored and must not be committed.

## 7. Encrypt (optional)

```bash
python -m eyeauth.inference encrypt models/eyeband_ir50_v0.1.onnx models/eyeband_ir50_v0.1.onnx.enc
```

This prints a new random key; store it in `.cache/keys/model.key` (`chmod 600`) or pass it as `EYEAUTH_MODEL_KEY`. Set
`EYEAUTH_MODEL_SHA256` to the SHA-256 of the plain ONNX file.
