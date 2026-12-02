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


"""Verify whether two photos show the same person, using only the eye region.

    python examples/verify_pair.py enrol.jpg probe.jpg                       # eye centres via InsightFace
    python examples/verify_pair.py a.jpg b.jpg --eyes 120,140,190,138 --eyes 98,120,170,121

Needs a model file you are entitled to use (see models/README.md). Automatic eye finding uses InsightFace's
detector, whose models are for non-commercial research only; pass --eyes to use your own landmarks instead.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eyeauth.inference import THRESHOLD_STRICT, EyeBand  # noqa: E402


def find_eyes(images):
    from eyeauth.detection import make_detector, pick_face

    det = make_detector(320)
    out = []
    for img in images:
        face = pick_face(det.get(img), img.shape)
        if face is None:
            sys.exit("no face found in one of the images")
        out.append((tuple(face.kps[0]), tuple(face.kps[1])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_a")
    ap.add_argument("image_b")
    ap.add_argument("--eyes", action="append", help="lx,ly,rx,ry for each image, in order")
    ap.add_argument("--model", default=None, help="model file (default: EYEAUTH_MODEL or models/)")
    args = ap.parse_args()
    images = [cv2.imread(p) for p in (args.image_a, args.image_b)]
    if any(i is None for i in images):
        sys.exit("could not read an image")
    if args.eyes:
        if len(args.eyes) != 2:
            sys.exit("give --eyes twice, one per image")
        eyes = []
        for e in args.eyes:
            lx, ly, rx, ry = map(float, e.split(","))
            eyes.append(((lx, ly), (rx, ry)))
    else:
        eyes = find_eyes(images)
    result = EyeBand(model_path=args.model).verify(images[0], eyes[0], images[1], eyes[1])
    verdict = "same person" if result["match"] else "different people"
    print(f"{result} -> {verdict} (strict threshold {THRESHOLD_STRICT})")


if __name__ == "__main__":
    main()
