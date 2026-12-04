---
title: Plant Disease Classifier
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Leaf disease classifier that says "uncertain" on unfamiliar photos
---

ResNet18 (INT8 ONNX) trained on PlantVillage, with a Mahalanobis out-of-distribution check:
photos that do not look like the training data get `status: "uncertain"` instead of a guess.

- UI: `/ui` · REST: `POST /predict` (multipart `file`) · docs: `/docs` · metrics: `/metrics`
- Code, training and evaluation: https://github.com/hohiphop1234/plant-disease-service
- No images or filenames are stored.
