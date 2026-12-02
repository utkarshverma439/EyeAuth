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
# Portions of this file (the IR-50 network definition: _BasicBlockIR, IR50) are adapted from AdaFace / CVLFace,
# Copyright (c) 2022 Minchul Kim, licensed under the MIT License. Those portions remain subject to the MIT
# License; see THIRD_PARTY_NOTICES.md for the full notice.

"""Pretrained face backbones (PyTorch), all taking RGB 112x112 normalised to [-1, 1] and returning 512-d.

- AdaFace IR-50 (WebFace4M), weights from Hugging Face minchul/cvlface_adaface_ir50_webface4m. The IR-50
  definition below is a minimal re-implementation of the CVLFace/AdaFace `Backbone` (MIT licence) with the same
  parameter names, so the published state dict loads strictly.
- EdgeFace-Base, weights from Idiap/EdgeFace-Base (CC BY-NC-SA 4.0: non-commercial). Architecture is timm's
  `edgenext_base` with a 512-d head, as in the EdgeFace repository.
- ImageNet ResNet-50 (timm) with a new 512-d head, for the "start from ImageNet" baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from eyeauth.paths import WEIGHTS


class _Flatten(nn.Module):
    def forward(self, x):
        return x.reshape(x.size(0), -1)


class _BasicBlockIR(nn.Module):
    def __init__(self, cin: int, depth: int, stride: int):
        super().__init__()
        if cin == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(nn.Conv2d(cin, depth, 1, stride, bias=False), nn.BatchNorm2d(depth))
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(cin), nn.Conv2d(cin, depth, 3, 1, 1, bias=False), nn.BatchNorm2d(depth), nn.PReLU(depth),
            nn.Conv2d(depth, depth, 3, stride, 1, bias=False), nn.BatchNorm2d(depth))

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class IR50(nn.Module):
    UNITS = [(64, 64, 3), (64, 128, 4), (128, 256, 14), (256, 512, 3)]

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        mods = []
        for cin, depth, n in self.UNITS:
            mods.append(_BasicBlockIR(cin, depth, 2))
            mods += [_BasicBlockIR(depth, depth, 1) for _ in range(n - 1)]
        self.body = nn.Sequential(*mods)
        self.output_layer = nn.Sequential(nn.BatchNorm2d(512), nn.Dropout(0.4), _Flatten(),
                                          nn.Linear(512 * 7 * 7, output_dim), nn.BatchNorm1d(output_dim, affine=False))

    def forward(self, x):
        return self.output_layer(self.body(self.input_layer(x)))

    def last_blocks(self):
        """Parameters unfrozen in stage 2: the last stage (3 blocks) and the output layer."""
        return list(self.body[-3:].parameters()) + list(self.output_layer.parameters())


def load_adaface_ir50() -> IR50:
    from safetensors.torch import load_file

    sd = load_file(str(WEIGHTS / "adaface_ir50" / "model.safetensors"))
    sd = {k.removeprefix("model.net."): v for k, v in sd.items()}
    m = IR50()
    m.load_state_dict(sd, strict=True)
    return m.eval()


class EdgeFace(nn.Module):
    def __init__(self):
        super().__init__()
        import timm

        self.model = timm.create_model("edgenext_base", pretrained=False)
        self.model.reset_classifier(512)

    def forward(self, x):
        return self.model(x)

    def last_blocks(self):
        return list(self.model.stages[3].parameters()) + list(self.model.head.parameters())


def load_edgeface_base() -> EdgeFace:
    sd = torch.load(WEIGHTS / "edgeface_base" / "edgeface_base.pt", map_location="cpu", weights_only=True)
    m = EdgeFace()
    m.load_state_dict(sd, strict=True)
    return m.eval()


class ImageNetResNet50(nn.Module):
    """ImageNet-initialised ResNet-50 with a 512-d embedding head (baseline). Input uses the same [-1, 1]
    normalisation as the face models; the first BN layers adapt during full fine-tuning."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import timm

        self.model = timm.create_model("resnet50.a1_in1k", pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.BatchNorm1d(512, affine=False))

    def forward(self, x):
        return self.head(self.model(x))

    def last_blocks(self):
        return list(self.parameters())


BACKBONES = {"adaface": load_adaface_ir50, "edgeface": load_edgeface_base, "imagenet": ImageNetResNet50}
