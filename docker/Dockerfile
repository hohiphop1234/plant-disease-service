# Serving image: ONNX Runtime only (no PyTorch), multi-stage, slim base, non-root.
# The model is NOT baked in: mount it at /app/artifacts (see docker-compose.yml)
# or set MODEL_PATH. Build from the repo root:
#   docker build -f docker/Dockerfile -t plant-disease-service .

FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements-serving.txt .
RUN pip install --prefix=/install -r requirements-serving.txt \
 && find /install -name "__pycache__" -type d -prune -exec rm -rf {} + \
 && find /install -name "tests" -type d -path "*site-packages/*" -prune -exec rm -rf {} +

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/model_ood.int8.onnx
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY src ./src
COPY configs/serving.yaml configs/labels.json ./configs/
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
