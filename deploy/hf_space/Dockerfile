# Hugging Face Docker Space. The Space repo holds only this Dockerfile, README.md and the
# model files; the code is cloned from GitHub at build time (pin REF to a commit for releases).
FROM python:3.11-slim
ARG REPO=https://github.com/hohiphop1234/plant-disease-service
ARG REF=main
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/artifacts/model_ood.int8.onnx PORT=7860
RUN apt-get update && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 user
RUN git clone --depth 1 --branch "$REF" "$REPO" /app \
 && pip install -r /app/requirements-serving.txt -r /app/requirements-space.txt
WORKDIR /app
COPY --chown=user model_ood.int8.onnx ood_threshold.json /app/artifacts/
USER user
EXPOSE 7860
CMD ["python", "-m", "src.serving.space_app"]
