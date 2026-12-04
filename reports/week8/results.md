# Week 8: thresholds and OOD in the API

Kaggle run notebook3c35aa3036 (GPU, 1,432 s). Everything below uses the **deployed model**
`model_ood.int8.onnx` (12.5 MB): ResNet18 with INT8 convolutions plus a Mahalanobis head
(L2-normalised penultimate features, FP32) that outputs `ood_score` next to `logits`.
- ONNX FP32 parity vs PyTorch: logits max abs diff 9.5e-6, OOD score max rel diff 1.9e-5.
- Thresholds are chosen on **PlantVillage val** (5,417 images) to accept 95% of them;
  every number below is on sets not used to pick the threshold.

## Accept / reject at the chosen thresholds

| Method | PV test accepted (5,459) | PlantDoc rejected (2,578) | Synthetic rejected (500) | CIFAR-10 rejected (2,000) | AUROC PD | AUROC synth | AUROC CIFAR |
|---|---|---|---|---|---|---|---|
| MSP | 94.7% | 96.0% | 99.0% | 99.0% | 0.9868 | 0.9964 | 0.9936 |
| Energy | 94.9% | 95.3% | 100.0% | 99.0% | 0.9869 | 0.9990 | 0.9956 |
| **Mahalanobis-L2 (deployed)** | **95.5%** | **99.5%** | **100.0%** | **100.0%** | **0.9984** | **0.9999** | **0.9997** |

Synthetic = noise, flat colours, gradients, green ellipses (the README example) and random shapes.
CIFAR-10 = 2,000 random test images (no plants), upscaled from 32x32.

## Classifier accuracy split by the OOD decision

| Method | PV test acc, accepted | PlantDoc acc, all | PlantDoc acc, accepted | PlantDoc acc, rejected |
|---|---|---|---|---|
| MSP | 100.0% | 13.3% | 44.2% | 12.0% |
| Energy | 99.9% | 13.3% | 43.3% | 11.8% |
| Mahalanobis-L2 | 99.9% | 13.3% | 64.3% | 13.0% |

## What this says
- The deployed detector keeps 95.5% of lab images (threshold set for 95% on val) and flags
  99.5% of field photos, all synthetic images and all CIFAR-10 images as `uncertain`.
- On PlantDoc the classifier is right only 13.3% of the time overall, so flagging almost
  everything is the correct behaviour. The few field photos it does accept are far more often
  right (64.3% with Mahalanobis, about 9 of 14 images; 44% for MSP on ~100 images), so the
  score does carry information about correctness, not only about "lab vs field".
  14 accepted images is a small sample; treat 64% as indicative.
- Week 7's caveat still holds: most of the separation is lab-style vs field-style photos.
  The service now says so honestly instead of answering with high confidence.
- PlantDoc accuracy here (13.3%, all 2,578 images, INT8) is lower than the week-2 figure
  (19.5%, the 236-image test split, PyTorch); different image set, same conclusion.

Deployed threshold file (`artifacts/ood_threshold.json`):
`{"method": "mahalanobis_l2", "threshold": -1027.04, "tpr_target": 0.95, "val_accept": 0.9502,
"model_file": "model_ood.int8.onnx", "model_sha256": "9df40fc430b04f3b"}`

## Spot check through the running API (local, INT8 OOD model)

| Image | Expected | API status | Label (confidence) | ood_score |
|---|---|---|---|---|
| PlantVillage `Tomato___Late_blight/0003faa8-...RS_Late.B 4946.JPG` | confident | confident | Tomato___Late_blight (1.00) | -441 |
| PlantDoc test `Tomato leaf late blight/110822-206-Tomato-blight.jpg` | uncertain | uncertain | Tomato___Late_blight (1.00) | -1386 |
| Synthetic green ellipse (README example) | uncertain | uncertain | Soybean___healthy (0.86) | -3408 |
| Random noise | uncertain | uncertain | Corn_(maize)___Common_rust_ (0.18) | -8546 |
| Flat green image | uncertain | uncertain | Corn_(maize)___healthy (0.28) | -5839 |

Threshold -1027. The PlantVillage image may come from the training split (the split is random),
so it only shows the plumbing, not generalisation. The PlantDoc photo is a useful edge case: the
label is actually right, yet it is flagged `uncertain` because it does not look like a lab photo.
That is the cost of this detector: it is conservative on every field photo, including the ones
the classifier happens to get right (see "accuracy split by the OOD decision" above).
