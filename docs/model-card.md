# Model card: eyeband_ir50_v0.1

**Not distributed with this repository.** The weights are research-only and non-commercial. See
[models/README.md](https://github.com/utkarshverma439/EyeAuth/blob/main/models/README.md) for why.

| | |
|---|---|
| Task | identity verification from the eye region (evaluated 1:1; `eyeauth.auth` also uses it for Face ID 1:N up to 100 accounts) |
| Architecture | IR-50 (AdaFace) + residual MLP adapter 512 → 1024 → 512, L2-normalised output |
| Starting weights | AdaFace IR-50 WebFace4M (CVLFace) |
| Teacher | the same AdaFace IR-50 on the full aligned face |
| Training data | 43,617 CelebA images of 2,221 training identities + 2,233 unlabelled photos (distillation only) |
| Losses | 1 − cos(student, teacher) + 0.1 × ArcFace (s = 32, m = 0.4) |
| Schedule | stage 1: adapter only, 4 epochs, lr 1e-3; stage 2: adapter + last IR stage + output layer, 3 epochs, lr 2e-4 (backbone 1e-5); AdamW, one-cycle, batch 128 |
| Selection | best epoch by EER on 6,000 CelebA validation images (4.59% untrained → 4.48%) |
| Input | `input` float32 [N,3,112,112], RGB, (pixel/255 − 0.5)/0.5; eye band from `eye_band()` |
| Output | `embedding` float32 [N,512], unit length; evaluated with band + mirror averaging |
| ONNX | opset 17, 178.6 MB; SHA-256 in `models/manifest.json`; ~64 ms/image on one CPU thread (Apple silicon) |
| Thresholds | pair-level: strict 0.3083 (FAR ≤ 0.1% on validation), balanced 0.2109. Sign-in uses separately calibrated thresholds (0.3522 / 0.4366 / 0.5085 for 1:1; 0.52-0.63 for Face ID), see [authentication.md](authentication.md#security-levels) |
| Licence | **not Apache 2.0**; non-commercial research only (AdaFace/WebFace and CelebA terms) |

## Evaluation (person-disjoint)

| Test | Threshold | Accuracy | EER | FAR | FRR |
|---|---|---|---|---|---|
| LFW 6,000 pairs, 10-fold | per fold | 99.22% ± 0.43 | | | |
| LFW | balanced | 99.23% | 0.73% | 0.80% | 0.73% |
| LFW | strict | 99.02% | | 0.07% | 1.90% |
| CelebA test (1,000 ids, 20k genuine / 100k impostor pairs) | balanced | 96.07% | 4.75% | 1.15% | 6.71% |
| CelebA test | strict | 94.31% | | 0.12% | 11.26% |

Comparison rows (CelebA test EER):
- full-face teacher: 3.25%
- eye band without training: 5.08%

## Known issues and risks

- LFW probably overlaps the backbone's WebFace training identities, so the LFW figures are optimistic.
- It was not evaluated on webcams, real masks, spoofs, or by demographic group.
- The model has no presentation-attack detection of its own; `eyeauth.auth` adds MiniFASNet liveness and a
  head-turn challenge, which have not been independently tested.
- It was evaluated for pair-wise 1:1 verification. Face ID (1:N) thresholds come from a separate calibration
  ([identification_calibration.json](results/identification_calibration.json)) and are limited to 100 accounts.

Full numbers: [results](results/results.md) and [results.json](results/results.json).
