# Week 2 baseline: PlantVillage test vs PlantDoc

Run: Kaggle GPU T4, `configs/train_kaggle.yaml` (ResNet18 ImageNet-pretrained, 5 epochs,
AdamW lr 1e-3, batch 64, seed 42). Train loss per epoch: 0.2208, 0.0928, 0.0679, 0.0584, 0.0506.

| Dataset | N | Accuracy | Macro-F1 |
|---|---|---|---|
| plantvillage_test | 5459 | 0.9245 | 0.9117 |
| plantdoc | 236 | 0.1356 | 0.0858 |
| **gap (first - second)** | | +0.7889 | +0.8259 |

Notes
- PlantDoc = official `test/` split (236 images), mapped onto 27 PlantVillage classes via
  `configs/plantdoc_to_plantvillage.yaml`. The model never sees PlantDoc in training.
- Macro-F1 averages over every class that appears in labels or predictions (same as
  scikit-learn), so PlantVillage classes the model predicts on PlantDoc but that PlantDoc
  lacks count as 0 and pull the score down.
- No learning-rate schedule or best-checkpoint selection yet; the last epoch is reported.
