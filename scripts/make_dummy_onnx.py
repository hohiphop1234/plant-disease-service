"""Write a tiny ONNX model with the real model's interface, for CI smoke tests.

input  "input":  float32 [N, 3, H, W]
output "logits": float32 [N, num_classes]
output "ood_score": float32 [N]  (max logit, stands in for the Mahalanobis head)
(GlobalAveragePool -> Flatten -> Gemm). Predictions are meaningless; only the
plumbing (container, API, ONNX Runtime) is being tested.
"""
import argparse
import json

import numpy as np


def build(num_classes: int, seed: int = 0):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    w = numpy_helper.from_array(rng.normal(size=(num_classes, 3)).astype(np.float32), "W")
    b = numpy_helper.from_array(np.zeros(num_classes, np.float32), "B")
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"]),
        helper.make_node("Gemm", ["flat", "W", "B"], ["logits"], transB=1),
        helper.make_node("ReduceMax", ["logits"], ["ood_score"], axes=[1], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "dummy",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, "H", "W"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", num_classes]),
         helper.make_tensor_value_info("ood_score", TensorProto.FLOAT, ["N"])],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/model_ood.int8.onnx")
    ap.add_argument("--labels", default="configs/labels.json")
    a = ap.parse_args()
    with open(a.labels, encoding="utf-8") as f:
        n = len(json.load(f))
    import onnx

    onnx.save(build(n), a.out)
    print(f"Wrote dummy model with {n} classes to {a.out}")
