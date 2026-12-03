# Serving image: ONNX Runtime only (no PyTorch)
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements-serving.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-serving.txt

FROM python:3.11-slim
RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY src ./src
COPY configs/serving.yaml configs/labels.json ./configs/
COPY artifacts ./artifacts
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
