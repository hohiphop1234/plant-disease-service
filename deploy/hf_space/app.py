"""Hugging Face Space entry point (Gradio SDK, ZeroGPU hardware, runs on CPU).

Gradio starts the server itself (the platform owns port 7860), so the UI is at `/` and the
REST API from src.serving.app is mounted under `/api` (`/api/predict`, `/api/docs`,
`/api/metrics`, ...). The service code is installed from GitHub (requirements.txt); this Space
only holds the model, its OOD threshold, labels and serving config, next to this file.
"""
import os

os.environ.setdefault("SERVING_CONFIG", "serving.yaml")
os.environ.setdefault("MODEL_PATH", "model_ood.int8.onnx")
os.environ.setdefault("LABELS_PATH", "labels.json")
os.environ.setdefault("OOD_THRESHOLD_PATH", "ood_threshold.json")
os.environ["PDS_BUILD_APP_ON_IMPORT"] = "0"
os.environ.setdefault("PDS_API_PREFIX", "/api")

try:  # ZeroGPU refuses to start unless at least one @spaces.GPU function exists.
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        """Never called: inference is ONNX Runtime on CPU."""
except ImportError:  # local runs without the `spaces` package
    pass

from starlette.routing import Mount  # noqa: E402

from src.serving.app import create_app  # noqa: E402
from src.serving.space_app import build_demo  # noqa: E402

api = create_app()
demo = build_demo(api)

if __name__ == "__main__":
    # ssr_mode=False: Python serves port 7860 directly, so the /api mount is reachable.
    demo.launch(prevent_thread_lock=True, ssr_mode=False)
    try:
        demo.app.router.routes.insert(0, Mount("/api", app=api))
        print("REST API mounted at /api", flush=True)
    except Exception as exc:  # noqa: BLE001 - the UI still works without the REST mount
        print(f"could not mount REST API: {exc!r}", flush=True)
    demo.block_thread()
