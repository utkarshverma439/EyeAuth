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


"""Calibrate face-only login (1:N identification) on person-disjoint CelebA identities.

Uses the eye embeddings cached by scripts/calibrate_policy.py (12 photos per identity). Each identity gets the
shipped template (3 variants x 3 photos, mean per variant) and a probe (1 effective frame). For a gallery of N
enrolled accounts:
  outsider false accept   a person with no account is logged in as someone:   max over N accounts >= T
  wrong-account accept    an enrolled person is logged in as someone else:     another account wins and >= T
  genuine accept          an enrolled person is logged in as themselves:       own score >= T and margin ok
Galleries are drawn at random (R repetitions per probe). Threshold chosen on validation, reported on test.

    python scripts/calibrate_identification.py --emb <policy_calibration.embeddings.npz>
"""
import argparse
import json
from pathlib import Path

import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def scores(emb):
    n = emb.shape[0]
    tmpl = unit(emb[:, :9].reshape(n, 3, 3, 512).mean(2))
    probe = unit(emb[:, 9])
    return np.einsum("pd,tvd->ptv", probe, tmpl).max(-1)          # [probe identity, account identity]


def simulate(S, N, T, margin, reps, rng):
    n = S.shape[0]
    out_fa = wrong = gen_ok = trials = 0
    for p in range(n):
        others = np.delete(np.arange(n), p)
        for _ in range(reps):
            g = rng.choice(others, N, replace=False)
            s = S[p, g]
            order = np.sort(s)
            best, second = order[-1], (order[-2] if N > 1 else -1.0)
            out_fa += best >= T and best - second >= margin            # outsider (p not enrolled)
            g2 = g[:-1]                                                # p enrolled: gallery = p + N-1 others
            s_own, s_oth = S[p, p], S[p, g2]
            top_other = s_oth.max() if len(s_oth) else -1.0
            if s_own >= T and s_own - top_other >= margin:
                gen_ok += 1
            elif top_other >= T and top_other > s_own and top_other - max(s_own, np.sort(s_oth)[-2] if len(s_oth) > 1 else -1) >= margin:
                wrong += 1
            trials += 1
    return out_fa / trials, wrong / trials, gen_ok / trials, trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default="docs/results/identification_calibration.json")
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    with np.load(args.emb) as z:
        Sv, St = scores(z["valid"]), scores(z["test"])
    rng = np.random.default_rng(0)
    report = {"probes_valid": int(Sv.shape[0]), "probes_test": int(St.shape[0]), "reps": args.reps, "rows": []}
    margin = 0.05
    for N in (10, 50, 100, 300):
        # pick the lowest threshold whose outsider FAR on validation is <= 1e-4, on a grid
        chosen = None
        for T in np.arange(0.40, 0.70, 0.01):
            fa, _, _, _ = simulate(Sv, N, T, margin, max(40, args.reps // 4), rng)
            if fa <= 1e-4:
                chosen = round(float(T), 2)
                break
        fa, wrong, ok, trials = simulate(St, N, chosen, margin, args.reps, rng)
        row = {"accounts": N, "margin": margin, "threshold": chosen, "test_trials": trials,
               "outsider_false_accept": fa, "wrong_account_accept": wrong, "genuine_accept": ok}
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
