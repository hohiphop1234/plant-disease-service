import numpy as np
import pytest


def test_dummy_model_has_serving_interface(tmp_path):
    onnx = pytest.importorskip("onnx")
    import onnxruntime as ort

    from scripts.make_dummy_onnx import build

    path = tmp_path / "m.onnx"
    onnx.save(build(38), str(path))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.zeros((2, 3, 224, 224), np.float32)})[0]
    assert out.shape == (2, 38)
