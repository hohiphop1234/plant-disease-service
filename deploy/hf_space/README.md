---
title: Plant Disease Classifier
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Leaf disease classifier that says uncertain on odd photos
---

ResNet18 (INT8 ONNX) trained on PlantVillage plus PlantDoc field photos, with a Mahalanobis out-of-distribution check:
photos that do not look like the training data get `status: "uncertain"` instead of a guess.

- UI: `/` · REST: `POST /api/predict` (multipart `file`) · docs: `/api/docs` · metrics: `/api/metrics`
- Code, training and evaluation: https://github.com/hohiphop1234/plant-disease-service
- No images or filenames are stored.

Space files: `app.py`, `requirements.txt` (installs the service from GitHub at a pinned commit),
`serving.yaml`, `labels.json`, `model_ood.int8.onnx`, `ood_threshold.json`.
