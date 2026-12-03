# Week 7: OOD detection, PlantVillage (ID) vs PlantDoc (OOD)

Kaggle GPU run (notebook58ba648a4e, Version 2, 259 s), week-2 model (PV test acc 0.9987).
- ID = PlantVillage **test** (5,459 images). Mahalanobis statistics fitted on PlantVillage **train** (43,429).
- OOD = every PlantDoc image: train split 2,342 + test split 236 = 2,578 field photos.
  The classifier never saw PlantDoc during training, so both splits are fair OOD data.
- Convention: higher score = more in-distribution. FPR@95TPR = share of PlantDoc images still
  accepted when the threshold keeps 95% of PlantVillage test images (lower is better).

| Method | Uses | AUROC (all PD) | FPR@95TPR (all PD) | AUROC (PD test) | FPR@95TPR (PD test) |
|---|---|---|---|---|---|
| MSP | softmax | 0.9886 | 0.0337 | 0.9892 | 0.0381 |
| Max logit | logits | 0.9887 | 0.0376 | 0.9892 | 0.0508 |
| Energy | logits | 0.9887 | 0.0376 | 0.9891 | 0.0508 |
| Mahalanobis | 512-d features | 0.9963 | 0.0097 | 0.9952 | 0.0127 |
| **Mahalanobis, L2-normalised features** | 512-d features | **0.9988** | **0.0043** | **0.9986** | **0.0085** |

(PlantDoc train split alone: MSP 0.9885 / 0.0333, Energy 0.9887 / 0.0363, Mahalanobis 0.9964 / 0.0094,
Mahalanobis-L2 0.9988 / 0.0038.)

## Reading the numbers
- All methods separate lab photos from field photos well; feature-space Mahalanobis is clearly
  best, cutting FPR@95TPR from ~3.4% (MSP) to ~0.4% (L2-normalised Mahalanobis).
- Energy and max-logit are almost identical here and slightly worse than MSP at 95% TPR.
- **Caveat:** PlantVillage photos share a uniform lab background, so part of what the detectors
  pick up is "not a PlantVillage-style photo" rather than "the classifier is about to be wrong".
  In practice this means almost every real field photo will be flagged, which is the honest
  answer for this model (19.5% accuracy on PlantDoc) but not proof that it can tell easy from
  hard field photos. Week 8 should add other OOD sets (non-plant images, synthetic shapes like
  the README example) and look at accuracy on the PlantDoc images that are *accepted*.
- One model, one seed, no input perturbation (no ODIN-style preprocessing); numbers will move a little across runs.

Saved on Kaggle (output of the run): `ood_scores.npz` (scores for PV val/test and PlantDoc,
labels, predictions) and `mahalanobis*.npz` (class means + precision matrix) for week 8
threshold selection and serving.
