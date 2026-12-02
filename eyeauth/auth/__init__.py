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


"""Eye-based authentication: register (up to 3 face variants per account), verify (1:1), step-up, delete, audit.

    from eyeauth.auth import EyeAuthPipeline
    with EyeAuthPipeline() as auth:
        auth.register("alice", "Natural", frames)
        result = auth.verify("alice", frames)          # result["step_up_token"] on success
        auth.add_variant("alice", "Mask / covered", frames, step_up_token=result["step_up_token"])

Rules: eyeauth/auth/pipeline.py; policy and thresholds: eyeauth/auth/config.py; docs/authentication.md.
"""
from eyeauth.auth.config import SECURITY_LEVELS, AuthConfig
from eyeauth.auth.locator import EyeLocator, EyeObservation, QualityError
from eyeauth.auth.pipeline import EyeAuthPipeline
from eyeauth.auth.reasons import Reason, message
from eyeauth.auth.store import TemplateStore

__all__ = ["EyeAuthPipeline", "AuthConfig", "SECURITY_LEVELS", "EyeLocator", "EyeObservation", "QualityError",
           "Reason", "message", "TemplateStore"]
