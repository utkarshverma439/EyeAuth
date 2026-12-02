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

"""Student = pretrained backbone + small residual adapter producing a unit-length 512-d identity vector."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualAdapter(nn.Module):
    """e + MLP(e). The last layer starts at zero, so before training the student equals the backbone."""

    def __init__(self, dim: int = 512, hidden: int = 1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, e):
        return e + self.mlp(e)


class Student(nn.Module):
    def __init__(self, backbone: nn.Module, use_adapter: bool = True):
        super().__init__()
        self.backbone = backbone
        self.adapter = ResidualAdapter() if use_adapter else nn.Identity()

    def forward(self, x):
        return F.normalize(self.adapter(self.backbone(x)), dim=-1)

    def set_trainable(self, stage: int, full: bool = False):
        """stage 1: adapter only; stage 2: adapter + last backbone blocks; full: everything."""
        for p in self.backbone.parameters():
            p.requires_grad = full
        if stage >= 2 and not full:
            for p in self.backbone.last_blocks():
                p.requires_grad = True
        for p in self.adapter.parameters():
            p.requires_grad = True


class ArcFaceHead(nn.Module):
    """Additive angular margin softmax (ArcFace) over training identities."""

    def __init__(self, n_classes: int, dim: int = 512, s: float = 32.0, m: float = 0.4):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = emb @ F.normalize(self.w, dim=-1).t()
        cos = cos.clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos.gather(1, labels[:, None]))
        target = torch.cos(theta + self.m)
        # keep monotonic when theta + m > pi
        target = torch.where(theta + self.m < math.pi, target, cos.gather(1, labels[:, None]) - self.m * math.sin(self.m))
        logits = cos.scatter(1, labels[:, None], target) * self.s
        return F.cross_entropy(logits, labels)
