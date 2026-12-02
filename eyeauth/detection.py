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
#
# Uses the InsightFace face detector (MIT-licensed code; its pretrained models are for non-commercial research
# only, see THIRD_PARTY_NOTICES.md).

"""Face detection with the InsightFace SCRFD detector (`det_10g`): one face box and five landmarks per face.

Shared by the sign-in system (eyeauth.auth.locator) and the training-data preparation (eyeauth.data.prep).
"""
from __future__ import annotations

from eyeauth.paths import INSIGHTFACE_ROOT


def make_detector(det_size: int = 320, threads: int | None = None, providers: list | None = None):
    from insightface.app import FaceAnalysis

    if threads:  # cap onnxruntime threads so parallel workers do not oversubscribe the CPU
        import onnxruntime as ort
        from insightface.model_zoo import model_zoo as mz

        cls = mz.PickableInferenceSession
        if not getattr(cls, "_eyeauth_patched", False):
            orig = cls.__init__

            def init(self, model_path, **kw):
                so = kw.pop("sess_options", None) or ort.SessionOptions()
                so.intra_op_num_threads = threads
                so.inter_op_num_threads = 1
                orig(self, model_path, sess_options=so, **kw)

            cls.__init__ = init
            cls._eyeauth_patched = True

    app = FaceAnalysis(name="buffalo_l", root=str(INSIGHTFACE_ROOT), allowed_modules=["detection"],
                       providers=providers or ["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def pick_face(faces, shape):
    """The subject: the largest face whose box contains the image centre, else the largest face."""
    if not faces:
        return None
    h, w = shape[:2]
    cx, cy = w / 2, h / 2
    area = lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    central = [f for f in faces if f.bbox[0] <= cx <= f.bbox[2] and f.bbox[1] <= cy <= f.bbox[3]]
    return max(central or faces, key=area)
