# Week 5: Docker image

Measured on GitHub Actions (`ubuntu-latest`), `docker image inspect --format '{{.Size}}'`,
workflow `docker-size.yml`, commit 2a41fc0. Both images measured the same way.

| Image | Base | Stages | Inference deps | Size (MB) |
|---|---|---|---|---|
| naive (`docker/Dockerfile.naive`) | python:3.11 | 1 | PyTorch + torchvision + training deps | 7022 |
| slim (`docker/Dockerfile`) | python:3.11-slim | 2 (builder + runtime) | ONNX Runtime, FastAPI | **106** |

About 66x smaller. What made the difference:
- PyTorch is only needed to train and export; serving uses ONNX Runtime.
- `python:3.11-slim` instead of the full Debian-based image.
- Multi-stage build: pip runs in a builder stage, only `site-packages` is copied over;
  `__pycache__` and bundled test folders are stripped.
- `.dockerignore` keeps data, MLflow runs, model files, tests and reports out of the context.
- The model is mounted at runtime (`./artifacts:/app/artifacts:ro`) instead of baked in,
  so a new model does not need a new image.

CI (`ci.yml`, job `docker`) builds the image, runs `docker compose up` with a tiny dummy
ONNX model that has the real model's interface (`scripts/make_dummy_onnx.py`), runs
`scripts/smoke_test.sh` (health, model-info, 200/415/400 on /predict) and pushes
`ghcr.io/hohiphop1234/plant-disease-service:latest` on main.
