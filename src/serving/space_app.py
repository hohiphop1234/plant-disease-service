"""Public demo: Gradio UI at /ui on top of the same FastAPI app (/predict, /metrics, ...).

Run locally:  python -m src.serving.space_app      (http://localhost:7860)
Hugging Face Spaces runs the same command (see deploy/hf_space/Dockerfile).
"""
import os

import gradio as gr
from fastapi.responses import RedirectResponse

from src.serving.app import create_app

INTRO = """# Plant disease classifier, with an "I'm not sure" answer

Upload a photo of a single leaf. The model (ResNet18, INT8 ONNX) was trained on **PlantVillage**
(lab photos of one leaf on a plain background, 38 classes, 99% accuracy on that kind of photo) plus
~2,000 real field photos from **PlantDoc**. On held-out field photos it is right about 63% of the
time, so treat its answer on a field photo as a hint, not a diagnosis. The service also checks
whether your photo looks like a leaf it has learned from; if it does not (another plant, not a
leaf, a drawing), it says **uncertain** instead of guessing.

No images or filenames are stored; only the prediction, scores and latency are logged.
"""


# Where the REST routes live relative to the UI (the HF Space mounts them under /api).
API = os.getenv("PDS_API_PREFIX", "")


def pretty(label: str) -> str:
    plant, _, disease = label.partition("___")
    return f"{plant.replace('_', ' ')}: {disease.replace('_', ' ')}"


def build_demo(app) -> gr.Blocks:
    predict_image, info = app.state.predict_image, app.state.info

    def run(img):
        if img is None:
            return None, "Upload a leaf photo to get a prediction."
        result, request_id = predict_image(img.convert("RGB"))
        top = {pretty(t.label): t.confidence for t in result.top3}
        thr = info.ood_threshold
        detail = (f"OOD score {result.ood_score:.0f} vs threshold {thr:.0f} "
                  f"({info.ood_method}) · request `{request_id}`" if thr is not None else "")
        if result.status == "uncertain":
            msg = ("### Uncertain: this photo does not look like the training data\n"
                   "It is probably a different plant, not a leaf, or a very unusual photo. "
                   "The model's "
                   f"best guess ({pretty(result.label)}) should **not** be trusted.\n\n{detail}")
        else:
            msg = (f"### {pretty(result.label)} ({result.confidence:.0%})\n"
                   "The photo looks like the training data, so the prediction is usable."
                   f"\n\n{detail}")
        return top, msg

    with gr.Blocks(title="Plant Disease Classifier") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            image = gr.Image(type="pil", label="Leaf photo", height=360)
            with gr.Column():
                status = gr.Markdown("Upload a leaf photo to get a prediction.")
                top3 = gr.Label(num_top_classes=3, label="Top-3 classes")
        image.change(run, inputs=image, outputs=[top3, status])
        gr.Markdown(
            f"Model `{info.model_file}` (sha256 `{info.model_sha256}`), version "
            f"`{info.model_version}`. REST API: `POST {API}/predict`, docs at `{API}/docs`, "
            f"metrics at `{API}/metrics`. Source: "
            "[github.com/hohiphop1234/plant-disease-service]"
            "(https://github.com/hohiphop1234/plant-disease-service)")
    return demo


def build_app():
    app = create_app()

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui")

    return gr.mount_gradio_app(app, build_demo(app), path="/ui")


app = build_app() if os.getenv("PDS_BUILD_APP_ON_IMPORT", "1") == "1" else None

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
