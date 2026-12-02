#!/usr/bin/env bash
# Copyright 2026 Utkarsh Verma
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Run on YOUR computer, from the repository root. Copies the model files to the Oracle VM in the layout that
# deploy/oracle/setup.sh expects (/srv/eyeauth/models). Model files never go through Git.
#
#   bash deploy/oracle/upload-models.sh ubuntu@203.0.113.10 [-i ~/.ssh/oracle_key]
set -euo pipefail

[[ $# -ge 1 ]] || { echo "usage: bash deploy/oracle/upload-models.sh user@vm-ip [ssh options]" >&2; exit 2; }
TARGET="$1"; shift
SSH_OPTS=("$@")

EYE_MODEL="${EYE_MODEL:-models/eyeband_ir50_v0.1.onnx.enc}"
LIVENESS_DIR="${LIVENESS_DIR:-models/liveness}"
DETECTOR="${DETECTOR:-$HOME/.insightface/models/buffalo_l/det_10g.onnx}"

for f in "$EYE_MODEL" "$LIVENESS_DIR/2.7_80x80_MiniFASNetV2.onnx" "$LIVENESS_DIR/4_0_0_80x80_MiniFASNetV1SE.onnx" "$DETECTOR"; do
  [[ -s "$f" ]] || { echo "missing: $f (set EYE_MODEL, LIVENESS_DIR or DETECTOR to its location)" >&2; exit 1; }
done
[[ "$EYE_MODEL" == *.enc ]] || { echo "upload the encrypted model (.onnx.enc), not the plain .onnx" >&2; exit 1; }

STAGE="/tmp/eyeauth-models-$$"
echo "Uploading model files to $TARGET ..."
ssh ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$TARGET" "mkdir -p $STAGE/liveness $STAGE/insightface/models/buffalo_l"
scp ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$EYE_MODEL" "$TARGET:$STAGE/eyeband_ir50_v0.1.onnx.enc"
scp ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$LIVENESS_DIR/2.7_80x80_MiniFASNetV2.onnx" "$LIVENESS_DIR/4_0_0_80x80_MiniFASNetV1SE.onnx" \
    "$TARGET:$STAGE/liveness/"
scp ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$DETECTOR" "$TARGET:$STAGE/insightface/models/buffalo_l/det_10g.onnx"
ssh ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$TARGET" "sudo mkdir -p /srv/eyeauth/models && sudo cp -r $STAGE/. /srv/eyeauth/models/ && rm -rf $STAGE"
echo "Done. The model key is NOT uploaded; setup.sh asks for it (keep it out of shell history and chat)."
