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

"""Filesystem locations used by every step. Everything large lives under .cache/ (git-ignored).

Override with environment variables:
  EYEAUTH_CACHE         downloads, aligned crops, checkpoints (default: <repo>/.cache)
  EYEAUTH_EYES_DATASET  optional unlabelled eye-photo folder with original/ and labeled/ (default: <repo>/data/human-eyes-dataset)
  INSIGHTFACE_ROOT      InsightFace model folder (default: ~/.insightface)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("EYEAUTH_CACHE", ROOT / ".cache")).expanduser()
WEIGHTS = CACHE / "weights"
PREP = CACHE / "prep"          # aligned crops + index files
RUNS = CACHE / "runs"          # checkpoints
REPORTS = ROOT / "reports"
EYES_DATASET = Path(os.environ.get("EYEAUTH_EYES_DATASET", ROOT / "data" / "human-eyes-dataset")).expanduser()
INSIGHTFACE_ROOT = Path(os.environ.get("INSIGHTFACE_ROOT", "~/.insightface")).expanduser()
