# Copyright 2026 Utkarsh Verma
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Calibrate the authentication policy's threshold for a target false-accept rate (FAR).

Simulates the exact decision rule of eyeauth.auth on person-disjoint CelebA identities:
  enrolment  V variants x E photos each; a variant's template is the mean of its photo vectors
  login      F frames, averaged into one probe vector
  score      max over the user's variants of cosine(probe, variant template)
Impostor trials: every identity's probe against every other identity's templates.
The threshold is chosen on CelebA validation identities and reported, unchanged, on CelebA test identities.

    EYEAUTH_CACHE=/path/to/cache python scripts/calibrate_policy.py --run ada_s2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eyeauth.data.datasets import celeba_splits, load_rows  # noqa: E402
from eyeauth.embed import embed_eyes  # noqa: E402
from eyeauth.metrics import threshold_at_far  # noqa: E402
from eyeauth.train import load_student  # noqa: E402

TARGETS = [1e-3, 1e-4, 1e-5]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def pick(rows, n_ids, per_id, seed):
    by = {}
    for r in rows:
        by.setdefault(r["identity"], []).append(r)
    rng = np.random.default_rng(seed)
    ids = [i for i, rs in sorted(by.items()) if len(rs) >= per_id]
    ids = [ids[i] for i in rng.permutation(len(ids))[:n_ids]]
    return [[by[i][j] for j in rng.permutation(len(by[i]))[:per_id]] for i in ids]


def scores(emb, variants, photos, frames):
    """emb: [n_ids, per_id, 512]. Returns genuine [n] and impostor [n*(n-1)] scores for the policy."""
    n = emb.shape[0]
    tmpl = unit(emb[:, : variants * photos].reshape(n, variants, photos, 512).mean(2))        # [n, V, 512]
    probe = unit(emb[:, variants * photos: variants * photos + frames].mean(1))              # [n, 512]
    s = np.einsum("pd,tvd->ptv", probe, tmpl).max(-1)                                        # [probe, template]
    gen = np.diag(s).copy()
    imp = s[~np.eye(n, dtype=bool)]
    return gen, imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ada_s2")
    ap.add_argument("--ids", type=int, default=900)
    ap.add_argument("--out", default="docs/results/policy_calibration.json")
    args = ap.parse_args()
    model, _ = load_student(args.run)
    sp = celeba_splits(load_rows("celeba"))
    # (variants, photos per variant, login frames). Webcam frames taken ~1 s apart are near-identical, so the
    # deployed threshold must hold for 1 effective frame: (3, 3, 1) is the worst case of the shipped policy.
    configs = [(1, 1, 1), (1, 3, 1), (3, 3, 1), (1, 3, 3), (3, 3, 3)]
    per_id = 12
    data = {}
    cache = Path(args.out).with_suffix(".embeddings.npz")  # git-ignored (*.npz): derived biometric data
    if cache.exists():
        with np.load(cache) as z:
            data = {k: z[k] for k in z.files}
    for split, seed in (("valid", 1), ("test", 2)):
        if split in data:
            continue
        groups = pick(sp[split], args.ids, per_id, seed)
        flat = [r for g in groups for r in g]
        print(f"{split}: embedding {len(flat)} images of {len(groups)} identities", flush=True)
        data[split] = embed_eyes(model, flat).reshape(len(groups), per_id, 512)
        np.savez(cache, **data)
    report = {"run": args.run, "identities_per_split": args.ids, "policies": []}
    for v, p, f in configs:
        vg, vi = scores(data["valid"], v, p, f)
        tg, ti = scores(data["test"], v, p, f)
        row = {"variants": v, "photos_per_variant": p, "login_frames": f,
               "valid_trials": {"genuine": int(len(vg)), "impostor": int(len(vi))},
               "test_trials": {"genuine": int(len(tg)), "impostor": int(len(ti))}, "targets": []}
        for far in TARGETS:
            thr = threshold_at_far(vi, far)
            row["targets"].append({"far_target": far, "threshold": round(thr, 4),
                                   "test_far": float((ti >= thr).mean()), "test_frr": float((tg < thr).mean()),
                                   "test_false_accepts": int((ti >= thr).sum())})
        row["test_at_0.3083"] = {"far": float((ti >= 0.3083).mean()), "frr": float((tg < 0.3083).mean())}
        report["policies"].append(row)
        print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
