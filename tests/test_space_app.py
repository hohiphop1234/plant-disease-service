import os

import numpy as np
import pytest
from PIL import Image


class FakeHeadPredictor:
    labels = ["Tomato___healthy", "Tomato___Late_blight", "Corn_(maize)___healthy"]
    has_ood_head = True

    def __init__(self, score):
        self.score = score

    def infer(self, image):
        return np.array([0.1, 4.0, 0.2], dtype=np.float32), self.score


@pytest.mark.parametrize("score,expected", [(-1.0, "Tomato: Late blight"), (-9.0, "Uncertain")])
def test_ui_function_matches_api_logic(score, expected, monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("PDS_BUILD_APP_ON_IMPORT", "0")
    from src.serving import space_app
    from src.serving.app import create_app

    cfg = {"model_version": "t", "max_upload_bytes": 10_000,
           "ood": {"method": "mahalanobis_l2", "threshold": -5.0}}
    app = create_app(FakeHeadPredictor(score), cfg)
    demo = space_app.build_demo(app)
    run = demo.fns[next(iter(demo.fns))].fn
    top, msg = run(Image.new("RGB", (20, 20)))
    assert expected in msg and "Tomato: Late blight" in top
    assert os.getenv("PDS_BUILD_APP_ON_IMPORT") == "0"
