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

"""Export a trained student to ONNX for the face service and check it against PyTorch.

Contract (used by service/services/eye_embedder.py):
  input  "input"      float32 [N,3,112,112], RGB, (pixel/255 - 0.5) / 0.5, eye band from geometry.eye_band_from_eyes
  output "embedding"  float32 [N,512], L2-normalised

Usage: python -m eyeauth.export_onnx --run ada_s2 [--out models/eyeband_ir50_v0.1.onnx]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch

from eyeauth.paths import REPORTS, ROOT
from eyeauth.train import load_student


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "models" / "eyeband_ir50_v0.1.onnx"))
    args = ap.parse_args()
    model, cfg = load_student(args.run)
    model = model.float().cpu().eval()
    x = torch.randn(4, 3, 112, 112).clamp(-1, 1)
    torch.onnx.export(model, x, args.out, input_names=["input"], output_names=["embedding"],
                      dynamic_axes={"input": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.out, so, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(["embedding"], {"input": x.numpy()})[0]
    cos = float((ref * got).sum(1).min())
    one = x[:1].numpy()
    for _ in range(3):
        sess.run(None, {"input": one})
    t = []
    for _ in range(20):
        t0 = time.perf_counter()
        sess.run(None, {"input": one})
        t.append((time.perf_counter() - t0) * 1000)
    info = {"run": args.run, "onnx": args.out, "min_cosine_torch_vs_onnx": cos,
            "ms_per_image_1_thread_median": float(np.median(t)), "config": cfg}
    print(json.dumps(info, indent=2))
    (REPORTS / "export.json").write_text(json.dumps(info, indent=2))
    if cos < 0.999:
        raise SystemExit(f"ONNX output differs from PyTorch (min cosine {cos:.5f})")


if __name__ == "__main__":
    main()
