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


"""Tests for eyeauth/inference.py. They use a tiny generated ONNX model, so no released weights are needed."""
import numpy as np
import pytest

from eyeauth import geometry as g
from eyeauth import inference as inf


def _tiny_onnx(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.random.default_rng(0).normal(size=(3, 512)).astype(np.float32), "w")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"]),
        helper.make_node("MatMul", ["flat", "w"], ["raw"]),
        helper.make_node("ReduceL2", ["raw", "axes"], ["norm"], keepdims=1),
        helper.make_node("Div", ["raw", "norm"], ["embedding"]),
    ]
    graph = helper.make_graph(nodes, "tiny",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", 3, 112, 112])],
                              [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["n", 512])],
                              initializer=[w, axes])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_inference_geometry_matches_training_geometry():
    img = np.random.default_rng(1).integers(0, 256, (300, 260, 3), dtype=np.uint8)
    for le, re in [((90, 120), (170, 118)), ((80.5, 140.2), (150.7, 131.9))]:
        np.testing.assert_array_equal(inf.eye_band(img, le, re), g.eye_band_from_eyes(img, le, re))


def test_encrypt_decrypt_round_trip_and_wrong_key(tmp_path):
    pytest.importorskip("cryptography")
    src = tmp_path / "m.onnx"
    src.write_bytes(b"not really a model" * 100)
    key = inf.encrypt_model(src, tmp_path / "m.enc")
    assert len(bytes.fromhex(key)) == 32
    assert inf.decrypt_model(tmp_path / "m.enc", key) == src.read_bytes()
    with pytest.raises(ValueError):
        inf.decrypt_model(tmp_path / "m.enc", "00" * 32)
    with pytest.raises(RuntimeError):
        inf.decrypt_model(tmp_path / "m.enc", key="")


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        inf.EyeBand(model_path=tmp_path / "absent.onnx")


def test_embed_compare_plain_and_encrypted(tmp_path):
    pytest.importorskip("cryptography")
    path = _tiny_onnx(tmp_path / "tiny.onnx")
    img = np.random.default_rng(2).integers(0, 256, (240, 240, 3), dtype=np.uint8)
    eyes = ((90, 110), (150, 110))
    plain = inf.EyeBand(model_path=path)
    v = plain.embed(img, eyes)
    assert v.shape == (512,) and abs(float(np.linalg.norm(v)) - 1) < 1e-5
    assert plain.compare(v, v)["match"] is True
    key = inf.encrypt_model(path, tmp_path / "tiny.enc")
    enc = inf.EyeBand(model_path=tmp_path / "tiny.enc", key=key)
    np.testing.assert_allclose(enc.embed(img, eyes), v, atol=1e-6)


def test_integrity_check_rejects_a_different_model(tmp_path):
    path = _tiny_onnx(tmp_path / "tiny.onnx")
    good = inf.sha256_of(path.read_bytes())
    inf.EyeBand(model_path=path, expected_sha256=good)
    with pytest.raises(ValueError):
        inf.EyeBand(model_path=path, expected_sha256="0" * 64)
