"""Hugging Face Space entry point (Gradio SDK).

The service code is installed from GitHub (requirements.txt); this Space only holds the model,
its OOD threshold, labels and serving config, all next to this file.
"""
import os

os.environ.setdefault("SERVING_CONFIG", "serving.yaml")
os.environ.setdefault("MODEL_PATH", "model_ood.int8.onnx")
os.environ.setdefault("LABELS_PATH", "labels.json")
os.environ.setdefault("OOD_THRESHOLD_PATH", "ood_threshold.json")
os.environ["PDS_BUILD_APP_ON_IMPORT"] = "0"

import uvicorn  # noqa: E402

from src.serving.space_app import build_app  # noqa: E402

app = build_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
