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

"""Eye-band identity embeddings distilled from pretrained face models."""
import os

# Memory safety on Apple silicon (unified memory shared with the OS and other jobs): cap the MPS allocator so
# an oversized batch raises a clear error instead of pushing the machine into swap. Override from the shell.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")  # must stay below the high ratio
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
