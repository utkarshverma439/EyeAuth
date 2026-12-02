# Third-party notices

EyeAuth's own source code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The components below are
**not** covered by that licence. They keep their own licences, and EyeAuth claims no ownership of them.

Licence information was checked against the upstream sources on 2026-12-02 (repository licence files, README
licence sections, and package metadata). Where something could not be verified, this file says so instead of
assuming it. Upstream terms can change; check them again before you redistribute anything.

## Summary

| Component | Used for | Code licence | Pretrained weights / data terms | Shipped here? |
|---|---|---|---|---|
| InsightFace | face detection and 5-point landmarks (`det_10g` from the `buffalo_l` pack) for face detection in the sign-in system, for building training crops and in the optional eye finder; 112x112 alignment template | MIT (stated in the InsightFace README) | **non-commercial research only** | No. Installed with pip; models download separately at runtime |
| AdaFace / CVLFace IR-50 (WebFace4M) | starting weights and distillation teacher for the eye-band model; IR-50 architecture (re-implemented) | MIT, Copyright (c) 2022 Minchul Kim | model card: "follow the license of the training dataset" (WebFace4M: non-commercial research) | Architecture code adapted (MIT notice kept). Weights not shipped |
| EdgeFace-Base (Idiap) | optional second backbone (experiments) | BSD 3-Clause | **CC BY-NC-SA 4.0** (non-commercial) | No |
| CelebA (MMLAB, CUHK) | training, validation and test images with identity labels | — | **non-commercial research only**; no commercial use of "any portion of derived data"; no redistribution | No |
| LFW (University of Massachusetts, Amherst) | test-only benchmark (official 6,000 pairs) | — | research benchmark; no explicit licence found in the copy used (see below) | No |
| Silent-Face-Anti-Spoofing (MiniFASNet) | passive liveness in `eyeauth/auth/liveness.py` | Apache-2.0 | model files: see the section below | No. The ONNX files go in `models/liveness/` (git-ignored) |
| PyPI dependencies | runtime and training | see the table at the end | — | No (installed by the user) |

## InsightFace

- Project: InsightFace: 2D and 3D Face Analysis Project
- Repository: https://github.com/deepinsight/insightface
- Website: https://www.insightface.ai/
- Python package: `insightface` (version 2.1 was used); package metadata author "InsightFace Contributors"

**Code licence.** The InsightFace README states: *"The code of InsightFace is released under the MIT License.
There is no limitation for both academic and commercial usage."* When this file was written, the GitHub licence
API reported no licence file at the repository root, and the PyPI package metadata has an empty licence field.
So no copyright holder or year could be verified beyond "InsightFace Contributors". Do not add one without
checking upstream.

**Model licence (separate).** The same README states: *"The training data containing the annotation (and the
models trained with these data) are available for non-commercial research purposes only. Both manual-downloading
models from our github repo and auto-downloading models with our python-library follow the above license policy
(which is for non-commercial research purposes only)."* The Python package README adds: *"The pretrained models
provided with this library are for non-commercial research only."* For commercial licensing of the open
recognition models (for example `buffalo_l`), InsightFace names recognition-oss-pack@insightface.ai.

**How EyeAuth uses InsightFace**
- At runtime, the `insightface` package downloads the `buffalo_l` pack to `~/.insightface`. Only its detector
  (`det_10g`) is used, through `eyeauth/detection.py`: by the sign-in system (`eyeauth/auth/locator.py`), in
  `eyeauth/data/prep.py` and `eyeauth/data/eyes_dataset.py`, and optionally to find eye centres
  (`examples/verify_pair.py`). EyeAuth does not ship, modify or redistribute any InsightFace model file.
- The 112x112 five-point alignment template (`ARCFACE_DST` in `eyeauth/geometry.py`; the two eye points in
  `eyeauth/inference.py`) is the template published with InsightFace's code.
- **The eye-band model was not fine-tuned from an InsightFace recognition model.** Its starting weights are
  AdaFace IR-50 (next section). InsightFace detections shaped its training crops, so its outputs also depend on
  InsightFace models.

EyeAuth does not claim ownership of InsightFace's implementation, models or alignment template.

## AdaFace / CVLFace

- Paper: Kim, Jain, Liu, "AdaFace: Quality Adaptive Margin for Face Recognition", CVPR 2022
- Code: https://github.com/mk-minchul/AdaFace and https://github.com/mk-minchul/CVLface (both MIT)
- Weights used: Hugging Face `minchul/cvlface_adaface_ir50_webface4m`. Its model card says: *"Please cite the
  orignal paper and follow the license of the training dataset."* The training dataset is WebFace4M (a subset of
  WebFace260M), released for non-commercial research. The weights are not redistributed here.

`eyeauth/models/backbones.py` re-implements the IR-50 network (`_BasicBlockIR`, `IR50`) so that the published
state dict loads. That portion is adapted from the MIT-licensed code:

```
MIT License

Copyright (c) 2022 Minchul Kim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## EdgeFace

- Repository: https://github.com/otroshi/edgeface, licensed under BSD 3-Clause, Copyright (c) 2024, Anjith George,
  Christophe Ecabert, Hatef Otroshi Shahreza, Ketan Kotwal, Sébastien Marcel, Idiap Research Institute.
- Weights: Hugging Face `Idiap/EdgeFace-Base`, licensed **CC BY-NC-SA 4.0**.
- EyeAuth uses no EdgeFace source code. It loads the published weights into timm's `edgenext_base` with a 512-d
  head (`eyeauth/models/backbones.py`), for experiments only. The weights are not redistributed. Any model
  derived from them inherits the non-commercial ShareAlike terms.

## Silent-Face-Anti-Spoofing (MiniFASNet liveness models)

- Repository: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing (Minivision). The GitHub licence API reports
  **Apache-2.0**. The LICENSE file is the standard Apache 2.0 text and names no copyright holder or year; none is
  added here.
- Used: the MiniFASNetV2 (crop scale 2.7) and MiniFASNetV1SE (crop scale 4.0) 80x80 anti-spoofing models in ONNX
  form, run by `eyeauth/auth/liveness.py` (own code: face crop at the scale encoded in the file name, softmax,
  class 1 = real, mean over models).
- The ONNX files used during development were copied from an existing local deployment. Their conversion from the
  upstream PyTorch checkpoints was not verified here. If you redistribute them, obtain them from the upstream
  repository and keep its LICENSE and attribution with them. They are not included in this repository.

## Datasets (downloaded by the user, never redistributed)

- **CelebA** (MMLAB, The Chinese University of Hong Kong), loaded from the Hugging Face mirror
  `flwrlabs/celeba`. The agreement states the dataset is *"available for non-commercial research purposes
  only"*. It also forbids exploiting *"any portion of the images and any portion of derived data"* for
  commercial purposes, and forbids further copying, publishing or distributing. A model trained on CelebA is
  derived data.
- **LFW** (Labeled Faces in the Wild, University of Massachusetts, Amherst), loaded from the Hugging Face mirror
  `logasja/lfw`, plus the official `pairs.txt`. The SHA-256 of `pairs.txt` is checked against the value
  scikit-learn publishes. No explicit licence was found in the copies used. LFW is used only as a test benchmark.
  Check its terms on the official site before any use.
- **Unlabelled eye photos** (optional, `EYEAUTH_EYES_DATASET`). The development copy appears to come from stock
  photo sources with watermarks; their rights were not established. Use only images you have the rights to.

## Model weights produced by EyeAuth

The training code produces derived weights, such as the eye-band student `eyeband_ir50_v0.1`. Those weights are
derived from the AdaFace WebFace4M weights and from CelebA, and their training crops came from InsightFace
detections. **They are not licensed under Apache 2.0.** They are not included in this repository, and they must
not be redistributed or used commercially unless every upstream rights holder allows it. Encrypting the weights
does not change any of these terms. See [models/README.md](models/README.md).

## Python dependencies

Installed by the user from PyPI; none are vendored here. Licences as declared in each package's metadata at the
versions tested:

| Package | Version tested | Declared licence |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause and others (see package) |
| opencv-python-headless | 5.1.0.95 | Apache 2.0 |
| onnxruntime | 1.32.0 | MIT |
| onnx | 1.23.2 | Apache-2.0 |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause |
| torch | 2.15.0 | as declared by the package (see its LICENSE) |
| torchvision | 0.29.2 | BSD |
| timm | 1.0.31 | Apache-2.0 |
| safetensors | 0.8.0 | Apache Software License |
| huggingface_hub | 2.5.0 | Apache-2.0 |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| pyarrow | 26.0.1 | Apache-2.0 |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| insightface | 2.1 | code MIT per upstream README (package metadata empty); models non-commercial |
| pytest (development) | 9.2.0 | MIT |
| fastapi (`auth`, `server`) | 0.165.0 | MIT |
| uvicorn (`auth`, `server`) | 0.55.0 | BSD-3-Clause |
| starlette (via FastAPI) | 1.10.0 | BSD-3-Clause |
| redis (`server`) | 8.2.0 | MIT |
| psycopg, psycopg-pool (`server`) | 3.3.9, 3.3.3 | **LGPL-3.0-only**: used unmodified as separately installed libraries; if you ship them inside an image, keep their licence text and let users replace them |
| prometheus-client (`server`) | 0.26.0 | Apache-2.0 AND BSD-2-Clause |
| httpx (development) | 0.29.0 | BSD-3-Clause |

## Server components in the deployment stack

Pulled as container images by `deploy/docker-compose.yml`; none are vendored or modified here.

| Component | Image | Licence |
|---|---|---|
| Caddy (HTTPS reverse proxy) | `caddy:2.11` | Apache-2.0 |
| PostgreSQL | `postgres:19-alpine` | PostgreSQL Licence (permissive) |
| Valkey (Redis-compatible cache) | `valkey/valkey:9-alpine` | BSD-3-Clause. Chosen over Redis 7.4+, whose licence is not OSI-approved; Redis-compatible services such as managed Redis also work via `EYEAUTH_REDIS_URL` |
| Python base image | `python:3.12-slim` (Debian) | PSF licence for Python; Debian packages under their own licences |

