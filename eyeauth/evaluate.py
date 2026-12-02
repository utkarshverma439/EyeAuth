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

"""Person-disjoint verification evaluation.

Protocols
  celeba_valid  pairs among CelebA validation identities: ONLY used to choose the decision threshold
  celeba_test   pairs among CelebA test identities (disjoint from train and valid)
  lfw           the official 6,000 LFW pairs (pairs.txt, 10 folds). Reported two ways: (a) the standard
                10-fold protocol (threshold chosen on 9 folds, tested on the 10th) and (b) the CelebA-valid
                threshold applied unchanged (cross-dataset, closest to deployment).
Accuracy is balanced accuracy (mean of genuine-accept and impostor-reject rates) on balanced pair sets.

Models (--model, repeatable)
  teacher:adaface | teacher:edgeface         full face (upper bound / ceiling)
  raw-eyes:adaface | raw-eyes:edgeface       frozen backbone on the eye band, no adapter (lower bound)
  run:<name>                                  trained student checkpoint .cache/runs/<name>/best.pt

Usage: python -m eyeauth.evaluate --model teacher:adaface --model run:ada_s1
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression

from eyeauth import metrics
from eyeauth.data.datasets import celeba_splits, load_rows
from eyeauth.embed import embed_eyes, embed_faces
from eyeauth.paths import CACHE, REPORTS

SEED = 1234


def celeba_pairs(rows, n_gen: int, n_imp: int, seed: int):
    rng = np.random.default_rng(seed)
    by_id: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_id.setdefault(r["identity"], []).append(i)
    gen = []
    for idx in by_id.values():
        if len(idx) > 1:
            idx = list(rng.permutation(idx)[:12])
            gen.extend(combinations(idx, 2))
    gen = np.array(gen)
    gen = gen[rng.permutation(len(gen))[:n_gen]]
    ident = np.array([r["identity"] for r in rows])
    a = rng.integers(0, len(rows), n_imp * 2)
    b = rng.integers(0, len(rows), n_imp * 2)
    keep = ident[a] != ident[b]
    imp = np.stack([a[keep], b[keep]], 1)[:n_imp]
    return gen, imp


def lfw_pairs(lfw_rows):
    """Official pairs.txt -> (pairs [n,2] of row indices or -1 if no face found, labels, folds)."""
    index = {r["id"]: i for i, r in enumerate(lfw_rows)}
    lines = (CACHE / "lfw" / "pairs.txt").read_text().strip().splitlines()
    _, n_per = map(int, lines[0].split())
    pairs, labels, folds = [], [], []
    for k, line in enumerate(lines[1:]):
        p = line.split("\t")
        if len(p) == 3:
            a, b, same = f"{p[0]}_{int(p[1]):04d}", f"{p[0]}_{int(p[2]):04d}", 1
        else:
            a, b, same = f"{p[0]}_{int(p[1]):04d}", f"{p[2]}_{int(p[3]):04d}", 0
        pairs.append((index.get(a, -1), index.get(b, -1)))
        labels.append(same)
        folds.append(k // (2 * n_per))
    return np.array(pairs), np.array(labels), np.array(folds)


def pair_scores(emb, pairs):
    s = np.full(len(pairs), -1.0, np.float32)  # a missing face counts as a non-match
    ok = (pairs >= 0).all(1)
    s[ok] = (emb[pairs[ok, 0]] * emb[pairs[ok, 1]]).sum(1)
    return s


def load_model(spec: str):
    """Returns (embed_fn(rows) -> np.ndarray, description)."""
    kind, name = spec.split(":", 1)
    from eyeauth.models.backbones import BACKBONES

    if kind == "teacher":
        m = BACKBONES[name]()
        return (lambda rows: embed_faces(m, rows)), f"{name} full face (teacher)"
    if kind == "raw-eyes":
        m = BACKBONES[name]()
        return (lambda rows: embed_eyes(m, rows)), f"{name} frozen, eye band, no adapter"
    if kind in ("run", "run-noflip"):
        from eyeauth.train import load_student

        m, cfg = load_student(name)
        flip = kind == "run"
        return (lambda rows: embed_eyes(m, rows, flip=flip)), cfg.get("description", name) + ("" if flip else " (no flip-average)")
    raise ValueError(spec)


def evaluate(spec: str) -> dict:
    embed_fn, desc = load_model(spec)
    celeba = celeba_splits(load_rows("celeba"))
    lfw_rows = load_rows("lfw")
    res = {"model": spec, "description": desc}

    vrows, trows = celeba["valid"], celeba["test"]
    v_emb, t_emb, l_emb = embed_fn(vrows), embed_fn(trows), embed_fn(lfw_rows)

    vg, vi = celeba_pairs(vrows, 20000, 100000, SEED)
    v_gen, v_imp = pair_scores(v_emb, vg), pair_scores(v_emb, vi)
    _, thr = metrics.best_accuracy_threshold(v_gen, v_imp)
    res["threshold_from_celeba_valid"] = thr
    secure = metrics.threshold_at_far(v_imp, 1e-3)  # for 1:1 sign-off use: at most 0.1% false accepts on validation
    res["secure_threshold_far_1e-3_from_celeba_valid"] = secure
    res["celeba_valid"] = metrics.summary(v_gen, v_imp)

    # 0-100 score: logistic fit on validation scores (balanced by class weight)
    x = np.concatenate([v_gen, v_imp])[:, None]
    y = np.concatenate([np.ones(len(v_gen)), np.zeros(len(v_imp))])
    lr = LogisticRegression(class_weight="balanced").fit(x, y)
    res["score_0_100"] = {"w": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]),
                          "formula": "100 / (1 + exp(-(w * cosine + b)))"}

    tg, ti = celeba_pairs(trows, 20000, 100000, SEED + 1)
    res["celeba_test"] = metrics.summary(pair_scores(t_emb, tg), pair_scores(t_emb, ti), thr)
    res["celeba_test"]["identities"] = len({r["identity"] for r in trows})
    res["celeba_test"]["at_secure_threshold"] = metrics.at_threshold(pair_scores(t_emb, tg), pair_scores(t_emb, ti), secure)

    pairs, labels, folds = lfw_pairs(lfw_rows)
    s = pair_scores(l_emb, pairs)
    res["lfw_missing_faces_in_pairs"] = int((pairs < 0).any(1).sum())
    accs = []
    for f in range(10):
        tr, te = folds != f, folds == f
        _, t = metrics.best_accuracy_threshold(s[tr & (labels == 1)], s[tr & (labels == 0)])
        accs.append(metrics.at_threshold(s[te & (labels == 1)], s[te & (labels == 0)], t)["accuracy"])
    res["lfw_10fold"] = {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs))}
    res["lfw_celeba_threshold"] = metrics.summary(s[labels == 1], s[labels == 0], thr)
    res["lfw_celeba_threshold"]["at_secure_threshold"] = metrics.at_threshold(s[labels == 1], s[labels == 0], secure)
    return res


def write_report(all_res: dict):
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(all_res, indent=2))
    pct = lambda v: f"{100 * v:.2f}"
    lines = [
        "# Eye-band verification results", "",
        "Person-disjoint. Threshold chosen once on CelebA validation identities (max balanced accuracy) and applied",
        "unchanged to the test sets. Accuracy = balanced accuracy on genuine/impostor pairs (%). FAR/FRR at that threshold.",
        "LFW 10-fold = standard protocol (threshold from the other 9 folds).", "",
        "| Model | Input | CelebA-test acc | CelebA-test EER | FAR | FRR | TAR@FAR1e-3 | LFW 10-fold acc | LFW acc (CelebA thr) | LFW EER | LFW FAR | LFW FRR |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in all_res.items():
        ct, lf = r["celeba_test"], r["lfw_celeba_threshold"]
        inp = "full face" if k.startswith("teacher") else "eye band"
        lines.append(
            f"| {r['description']} | {inp} | {pct(ct['at_fixed_threshold']['accuracy'])} | {pct(ct['eer'])} | "
            f"{pct(ct['at_fixed_threshold']['far'])} | {pct(ct['at_fixed_threshold']['frr'])} | {pct(ct['tar_at_far_1e-3'])} | "
            f"{pct(r['lfw_10fold']['accuracy_mean'])} ± {pct(r['lfw_10fold']['accuracy_std'])} | "
            f"{pct(lf['at_fixed_threshold']['accuracy'])} | {pct(lf['eer'])} | {pct(lf['at_fixed_threshold']['far'])} | "
            f"{pct(lf['at_fixed_threshold']['frr'])} |")
    lines += ["", "## At the strict threshold (FAR <= 0.1% on CelebA validation)", "",
              "| Model | threshold | CelebA-test FAR | CelebA-test FRR | LFW FAR | LFW FRR |", "|---|---|---|---|---|---|"]
    for r in all_res.values():
        if "secure_threshold_far_1e-3_from_celeba_valid" not in r:
            continue
        a, b = r["celeba_test"]["at_secure_threshold"], r["lfw_celeba_threshold"]["at_secure_threshold"]
        lines.append(f"| {r['description']} | {r['secure_threshold_far_1e-3_from_celeba_valid']:.4f} | {pct(a['far'])} | "
                     f"{pct(a['frr'])} | {pct(b['far'])} | {pct(b['frr'])} |")
    any_r = next(iter(all_res.values()), None)
    if any_r:
        lines += ["", f"CelebA-test: {any_r['celeba_test']['identities']} identities, "
                      f"{any_r['celeba_test']['n_genuine']} genuine / {any_r['celeba_test']['n_impostor']} impostor pairs. "
                      f"LFW: 6000 official pairs; pairs with an undetected face count as non-match "
                      f"({any_r['lfw_missing_faces_in_pairs']} pairs)."]
    (REPORTS / "results.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    args = ap.parse_args()
    path = REPORTS / "results.json"
    all_res = json.loads(path.read_text()) if path.exists() else {}
    for spec in args.model:
        r = evaluate(spec)
        all_res[spec] = r
        print(json.dumps({k: r[k] for k in ("model", "lfw_10fold")}, indent=None),
              "celeba_test acc", round(r["celeba_test"]["at_fixed_threshold"]["accuracy"], 4), "eer", round(r["celeba_test"]["eer"], 4))
        write_report(all_res)


if __name__ == "__main__":
    main()
