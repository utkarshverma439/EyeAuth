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

"""Train an eye-band student by distillation from a full-face teacher (+ optional ArcFace margin loss).

Stage 1: backbone frozen, only the residual adapter trains.
Stage 2: start from a stage-1 run, also unfreeze the backbone's last blocks at a low learning rate.
Baseline: ImageNet ResNet-50, everything trainable, same losses and data.

Examples
  python -m eyeauth.train --name ada_s1 --backbone adaface --teacher adaface --stage 1 --epochs 4
  python -m eyeauth.train --name ada_s2 --backbone adaface --teacher adaface --stage 2 --init ada_s1 --epochs 4
  python -m eyeauth.train --name imnet --backbone imagenet --teacher adaface --full --epochs 8
"""
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eyeauth import metrics
from eyeauth.data.datasets import EyeBands, celeba_splits, load_rows
from eyeauth.embed import device, embed_eyes
from eyeauth.evaluate import SEED, celeba_pairs, pair_scores
from eyeauth.models.adapter import ArcFaceHead, Student
from eyeauth.models.backbones import BACKBONES
from eyeauth.paths import CACHE, RUNS
from eyeauth.teacher_cache import training_rows


def build_student(backbone: str, adapter: bool = True) -> Student:
    return Student(BACKBONES[backbone](), use_adapter=adapter)


def load_student(name: str):
    ck = torch.load(RUNS / name / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = build_student(cfg["backbone"], cfg.get("adapter", True)) if cfg["backbone"] != "imagenet" else Student(
        BACKBONES["imagenet"](pretrained=False), use_adapter=cfg.get("adapter", True))
    m.load_state_dict(ck["model"])
    return m.eval(), cfg


def val_eer(model, vrows, vg, vi, workers: int) -> float:
    emb = embed_eyes(model, vrows, flip=False, batch=128, workers=workers)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return metrics.eer(pair_scores(emb, vg), pair_scores(emb, vi))[0]


def mem_str() -> str:
    """Peak resident memory of this process and current MPS allocation, for the live log."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    mps = torch.mps.current_allocated_memory() / 2**30 if torch.backends.mps.is_available() else 0.0
    return f"rss_peak {rss:.1f}G mps {mps:.1f}G"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", choices=list(BACKBONES), required=True)
    ap.add_argument("--teacher", choices=["adaface", "edgeface"], required=True)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--full", action="store_true", help="train every backbone parameter (ImageNet baseline)")
    ap.add_argument("--init", default=None, help="start from this run's best.pt (stage 2)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3, help="adapter / head learning rate")
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--arcface", type=float, default=0.1, help="weight of the ArcFace term (0 = distillation only)")
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-images", type=int, default=6000)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after this many steps")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = device()
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    rows = training_rows()
    with np.load(CACHE / "teacher" / f"{args.teacher}.npz") as t:  # NpzFile re-reads on every access: load once
        t_ids, t_emb = t["ids"], t["emb"]
    tid = {str(k): i for i, k in enumerate(t_ids)}
    keep = [r for r in rows if r["id"] in tid]
    targets = t_emb[[tid[r["id"]] for r in keep]].astype(np.float32)
    ids = sorted({r["identity"] for r in keep if r["identity"]})
    id_map = {k: i for i, k in enumerate(ids)}
    labels = np.array([id_map.get(r["identity"], -1) if r["identity"] else -1 for r in keep])
    print(f"train images {len(keep)}, identities {len(ids)}, unlabelled {(labels < 0).sum()}")

    vrows = celeba_splits(load_rows("celeba"))["valid"]
    vrows = [vrows[i] for i in np.random.default_rng(SEED).permutation(len(vrows))[: args.val_images]]
    vg, vi = celeba_pairs(vrows, 8000, 40000, SEED)

    if args.backbone == "imagenet":
        model = Student(BACKBONES["imagenet"](pretrained=True), use_adapter=not args.no_adapter)
    else:
        model = build_student(args.backbone, not args.no_adapter)
    if args.init:
        model.load_state_dict(torch.load(RUNS / args.init / "best.pt", map_location="cpu", weights_only=False)["model"])
    model.set_trainable(args.stage, full=args.full)
    model.to(dev)
    head = ArcFaceHead(len(ids)).to(dev) if args.arcface > 0 else None

    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": list(model.adapter.parameters()), "lr": args.lr}]
    if bb_params:
        groups.append({"params": bb_params, "lr": args.lr if args.full else args.backbone_lr})
    if head is not None:
        groups.append({"params": head.parameters(), "lr": args.lr * 10})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    ds = EyeBands(keep, train=True, targets=targets, labels=labels)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=False, prefetch_factor=2)
    steps = args.epochs * (args.max_steps or len(dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)

    config = {k: v for k, v in vars(args).items()}
    config["description"] = (
        f"{args.backbone} student, {'full fine-tune' if args.full else f'stage {args.stage}'}, teacher {args.teacher}"
        f"{', ArcFace λ=' + str(args.arcface) if args.arcface > 0 else ', distillation only'}"
        f"{', no adapter' if args.no_adapter else ''}")
    best = val_eer(model, vrows, vg, vi, args.workers)
    print(f"EPOCH 0/{args.epochs} (before training): val EER {best:.4f} {mem_str()}", flush=True)
    torch.save({"model": model.state_dict(), "config": config, "val_eer": best, "epoch": 0}, out / "best.pt")
    log = [{"epoch": 0, "val_eer": best}]
    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        model.train()
        if not args.full:
            model.backbone.eval()  # frozen BN statistics and no dropout in the pretrained backbone
        t0, tot, n = time.time(), {"distill": 0.0, "arc": 0.0}, 0
        for step, (x, tgt, lab) in enumerate(dl):
            if args.max_steps and step >= args.max_steps:
                break
            x, tgt, lab = x.to(dev, non_blocking=True), tgt.to(dev), lab.to(dev)
            e = model(x)
            loss_d = (1 - (e * F.normalize(tgt, dim=-1)).sum(-1)).mean()
            loss = loss_d
            m = lab >= 0
            if head is not None and m.any():
                loss_a = head(e[m], lab[m])
                loss = loss + args.arcface * loss_a
                tot["arc"] += float(loss_a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot["distill"] += float(loss_d)
            n += 1
            if step % 100 == 0:
                print(f"  ep {ep}/{args.epochs} step {step}/{len(dl)} distill {tot['distill'] / n:.4f} "
                      f"arc {tot['arc'] / n:.3f} {n * args.batch / (time.time() - t0):.0f} img/s {mem_str()}", flush=True)
        v = val_eer(model, vrows, vg, vi, args.workers)
        log.append({"epoch": ep, "val_eer": v, "distill": tot["distill"] / max(n, 1), "arc": tot["arc"] / max(n, 1),
                    "seconds": time.time() - t0})
        print(f"EPOCH {ep}/{args.epochs} done: val EER {v:.4f} (best {min(best, v):.4f}) distill {tot['distill'] / max(n, 1):.4f} "
              f"time {time.time() - t0:.0f}s {mem_str()}", flush=True)
        if v < best:
            best = v
            torch.save({"model": model.state_dict(), "config": config, "val_eer": v, "epoch": ep}, out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=2))
    print(f"best val EER {best:.4f}")


if __name__ == "__main__":
    main()
