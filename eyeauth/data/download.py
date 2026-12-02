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

"""Download everything the pipeline needs into .cache/ (each source in its own folder).

  weights/adaface_ir50   Hugging Face minchul/cvlface_adaface_ir50_webface4m (model.safetensors only is loaded)
  weights/edgeface_base  Hugging Face Idiap/EdgeFace-Base (CC BY-NC-SA 4.0)
  celeba/                Hugging Face flwrlabs/celeba parquet shards: valid + test + the first N train shards
  lfw/hf/                Hugging Face logasja/lfw (all 13,233 original LFW images)
  lfw/pairs.txt          official LFW 6,000-pair protocol, SHA-256 checked against scikit-learn's published hash

Usage: python -m eyeauth.data.download [--train-shards 8]
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request

from eyeauth.paths import CACHE, WEIGHTS

LFW_PAIRS_SHA256 = "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592"
LFW_PAIRS_URL = "https://raw.githubusercontent.com/davidsandberg/facenet/master/data/pairs.txt"


def main():
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shards", type=int, default=8, help="CelebA train shards (of 19, ~8.5k images each)")
    args = ap.parse_args()

    hf_hub_download("minchul/cvlface_adaface_ir50_webface4m", "model.safetensors", local_dir=WEIGHTS / "adaface_ir50")
    hf_hub_download("Idiap/EdgeFace-Base", "edgeface_base.pt", local_dir=WEIGHTS / "edgeface_base")

    shards = [f"valid-0000{i}-of-00003.parquet" for i in range(3)] + [f"test-0000{i}-of-00003.parquet" for i in range(3)]
    shards += [f"train-{i:05d}-of-00019.parquet" for i in range(args.train_shards)]
    for s in shards:
        hf_hub_download("flwrlabs/celeba", f"img_align+identity+attr/{s}", repo_type="dataset", local_dir=CACHE / "celeba")

    hf_hub_download("logasja/lfw", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir=CACHE / "lfw" / "hf")
    pairs = CACHE / "lfw" / "pairs.txt"
    if not pairs.exists():
        req = urllib.request.Request(LFW_PAIRS_URL, headers={"User-Agent": "eyeauth-downloader"})
        pairs.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    digest = hashlib.sha256(pairs.read_bytes()).hexdigest()
    if digest != LFW_PAIRS_SHA256:
        pairs.unlink()
        raise SystemExit(f"pairs.txt checksum mismatch ({digest})")
    print("downloads complete")


if __name__ == "__main__":
    main()
