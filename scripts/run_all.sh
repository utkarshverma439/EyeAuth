#!/bin/zsh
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
# Full experiment pipeline, one GPU job at a time (keeps memory bounded). Live log: .cache/logs/pipeline.log
set -e
cd "$(dirname "$0")/.."
py() { .venv/bin/python -u "$@"; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "STEP teacher embeddings"
py -m eyeauth.teacher_cache --teacher adaface
py -m eyeauth.teacher_cache --teacher edgeface

log "STEP AdaFace stage 1 (adapter only)"
py -m eyeauth.train --name ada_s1 --backbone adaface --teacher adaface --stage 1 --epochs ${S1_EPOCHS:-4} --lr 1e-3
log "STEP AdaFace stage 2 (last blocks unfrozen)"
py -m eyeauth.train --name ada_s2 --backbone adaface --teacher adaface --stage 2 --init ada_s1 --epochs ${S2_EPOCHS:-3} --lr 2e-4 --backbone-lr 1e-5

log "STEP EdgeFace stage 1"
py -m eyeauth.train --name edge_s1 --backbone edgeface --teacher edgeface --stage 1 --epochs ${S1_EPOCHS:-4} --lr 1e-3
log "STEP EdgeFace stage 2"
py -m eyeauth.train --name edge_s2 --backbone edgeface --teacher edgeface --stage 2 --init edge_s1 --epochs ${S2_EPOCHS:-3} --lr 2e-4 --backbone-lr 1e-5

log "STEP ImageNet ResNet-50 baseline (full fine-tune, AdaFace teacher)"
py -m eyeauth.train --name imnet --backbone imagenet --teacher adaface --full --epochs ${IMNET_EPOCHS:-6} --lr 3e-4 --batch 96

log "STEP ablation: AdaFace stage 1 without ArcFace"
py -m eyeauth.train --name ada_s1_noarc --backbone adaface --teacher adaface --stage 1 --epochs ${S1_EPOCHS:-4} --lr 1e-3 --arcface 0

log "STEP evaluate"
py -m eyeauth.evaluate --model teacher:adaface --model teacher:edgeface --model raw-eyes:adaface --model raw-eyes:edgeface \
  --model run:ada_s1 --model run:ada_s2 --model run-noflip:ada_s2 --model run:edge_s1 --model run:edge_s2 \
  --model run:imnet --model run:ada_s1_noarc
log "PIPELINE DONE"
