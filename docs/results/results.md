# Eye-band verification results

Person-disjoint. Threshold chosen once on CelebA validation identities (max balanced accuracy) and applied
unchanged to the test sets. Accuracy = balanced accuracy on genuine/impostor pairs (%). FAR/FRR at that threshold.
LFW 10-fold = standard protocol (threshold from the other 9 folds).

| Model | Input | CelebA-test acc | CelebA-test EER | FAR | FRR | TAR@FAR1e-3 | LFW 10-fold acc | LFW acc (CelebA thr) | LFW EER | LFW FAR | LFW FRR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adaface student, stage 2, teacher adaface, ArcFace λ=0.1 | eye band | 96.07 | 4.75 | 1.15 | 6.71 | 88.19 | 99.22 ± 0.43 | 99.23 | 0.73 | 0.80 | 0.73 |
| adaface frozen, eye band, no adapter | eye band | 95.90 | 5.08 | 1.85 | 6.36 | 88.00 | 99.17 ± 0.43 | 99.13 | 0.80 | 1.10 | 0.63 |
| adaface full face (teacher) | full face | 97.85 | 3.25 | 0.33 | 3.98 | 95.66 | 99.82 ± 0.22 | 99.77 | 0.27 | 0.17 | 0.30 |

## At the strict threshold (FAR <= 0.1% on CelebA validation)

| Model | threshold | CelebA-test FAR | CelebA-test FRR | LFW FAR | LFW FRR |
|---|---|---|---|---|---|
| adaface student, stage 2, teacher adaface, ArcFace λ=0.1 | 0.3083 | 0.12 | 11.26 | 0.07 | 1.90 |
| adaface frozen, eye band, no adapter | 0.2996 | 0.10 | 11.92 | 0.00 | 2.30 |
| adaface full face (teacher) | 0.2380 | 0.12 | 4.30 | 0.10 | 0.30 |

CelebA-test: 1000 identities, 20000 genuine / 100000 impostor pairs. LFW: 6000 official pairs; pairs with an undetected face count as non-match (0 pairs).

## Sign-in thresholds

These are pair-level results for one image against one image. The sign-in system (`eyeauth.auth`) uses thresholds
calibrated for its own decision rule (best of up to 3 looks, several login frames):
- 1:1 security levels: [policy_calibration.json](policy_calibration.json), from `scripts/calibrate_policy.py`;
- Face ID (1:N): [identification_calibration.json](identification_calibration.json), from
  `scripts/calibrate_identification.py`.

See [authentication.md](../authentication.md) for how they are used.
