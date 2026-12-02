# Week 2: PlantVillage test vs PlantDoc

## Current model (Kaggle Version 2)

ResNet18 ImageNet-pretrained, `configs/train_kaggle.yaml`: 8 epochs, AdamW lr 3e-4 with cosine
schedule, batch 64, seed 42, no label smoothing. The checkpoint with the best PlantVillage
**val** accuracy is kept (epoch 6, val acc 0.9982); test sets are only used for the table below.

| Dataset | N | Accuracy | Macro-F1 |
|---|---|---|---|
| plantvillage_test | 5459 | 0.9987 | 0.9981 |
| plantdoc | 236 | 0.1949 | 0.1407 |
| **gap (first - second)** | | +0.8038 | +0.8574 |

Per-epoch log:

| Epoch | Train loss | Val acc | Val macro-F1 |
|---|---|---|---|
| 1 | 0.1571 | 0.9830 | 0.9779 |
| 2 | 0.0467 | 0.9348 | 0.9215 |
| 3 | 0.0286 | 0.9891 | 0.9864 |
| 4 | 0.0172 | 0.9954 | 0.9934 |
| 5 | 0.0065 | 0.9946 | 0.9916 |
| 6 | 0.0031 | **0.9982** | 0.9963 |
| 7 | 0.0015 | 0.9976 | 0.9957 |
| 8 | 0.0011 | 0.9982 | 0.9966 |

## Earlier baseline (Kaggle Version 1)

5 epochs, constant lr 1e-3, last epoch: PlantVillage test acc 0.9245 / macro-F1 0.9117,
PlantDoc acc 0.1356 / macro-F1 0.0858. The schedule + best-on-val change fixed the
PlantVillage score; PlantDoc stays low either way, which is the domain-shift story.

## Notes
- PlantDoc = official `test/` split (236 images), mapped onto 27 PlantVillage classes via
  `configs/plantdoc_to_plantvillage.yaml`. The model never sees PlantDoc in training.
- With 236 images, PlantDoc numbers carry roughly +/-5 points of sampling noise.
- Macro-F1 averages over every class that appears in labels or predictions (same as
  scikit-learn), so PlantVillage classes predicted on PlantDoc but absent from it count as 0.
