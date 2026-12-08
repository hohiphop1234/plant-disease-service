# Week 13: training with field photos

Kaggle run notebook1b73c2c309, version 2 (GPU T4, 5,386 s), code at commit `19602a4`,
`scripts/kaggle_week13.sh`. Same ResNet18, schedule (8 epochs, AdamW 3e-4, cosine) and seed as week 2.

## Data

- **PlantDoc field photos for training:** PlantDoc `train/`, mapped to PlantVillage classes, split
  85/15 per class into 1,980 train and 350 val images (`data/plantdoc_field`).
  - 11 images that were byte-identical to PlantDoc **test** images were dropped, plus one duplicate
    inside train. Without that check the test score would be inflated.
- **PlantDoc test** is the same 236 photos as in week 2. They were never used for training,
  checkpoint selection or thresholds.
- **PlantVillage** uses the same seeded 80/10/10 split as before.

Two runs, to separate the effect of augmentation from the effect of field data:

| Run | Training data | Augmentation | Checkpoint chosen on |
|---|---|---|---|
| `aug_only` | PlantVillage | "field": random crop (35-100%), flips, rotation ±20°, colour/brightness jitter, blur | PV val |
| `pv_plus_field` | PlantVillage + PlantDoc field train, field photos = 30% of every epoch (oversampled) | same | mean of PV val and field val accuracy |

## Classifier (PyTorch, held-out test sets)

| Model | Best epoch | PV test acc | PlantDoc test acc | PlantDoc macro-F1 |
|---|---|---|---|---|
| Baseline (week 2: PV only, flip) | 6 | 99.87% | 19.49% | 0.141 |
| `aug_only` | 8 | 99.71% | 20.76% | 0.147 |
| **`pv_plus_field`** | 7 | 99.03% | **64.83%** | **0.594** |

Per-epoch accuracy on the field val set for `pv_plus_field` (350 photos):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8 |
|---|---|---|---|---|---|---|---|---|
| PV val acc | 92.1% | 96.8% | 95.6% | 97.6% | 98.3% | 99.0% | **99.3%** | 99.3% |
| Field val acc | 57.1% | 56.0% | 58.3% | 62.9% | 62.9% | 65.4% | **68.0%** | 67.4% |

- **Augmentation alone does almost nothing** for field photos: +1.3 points, which is within the
  noise of a 236-image test set (about ±5 points).
- **Labelled field photos are what matter:** about 2,000 of them (4% of the training images)
  raise field accuracy from 19.5% to 64.8% (3.3x). PlantVillage drops by 0.8 points.
- Field accuracy is still climbing slowly at epoch 7-8. More field data or longer training
  would probably help; 65% is far from "solved".

## Deployed service (INT8 model with the OOD head, same held-out sets)

- **How the new OOD head was built:** Mahalanobis statistics were refitted on PlantVillage train
  plus field train features, and the convolutions were quantized to INT8 (calibrated on both val sets).
- **How the threshold was chosen:** the lower of the two thresholds that keep 95% of
  PlantVillage val and 95% of field val.
- **How the week-8 model was compared:** it ran on exactly the same images with its own
  shipped threshold.

| Model / OOD method | PV test accepted | PlantDoc test accepted | Synthetic rejected | CIFAR-10 rejected | PlantDoc acc (all) | PlantDoc acc (accepted) | **PlantDoc accepted *and* right** |
|---|---|---|---|---|---|---|---|
| Week 8 model, Mahalanobis-L2 | 95.5% | 0.8% | 100% | 100% | 18.6% | 100% (2 photos) | **0.8%** |
| Field model, MSP | 99.9% | 95.3% | 57.0% | 38.0% | 63.1% | 65.8% | 62.7% |
| Field model, Energy | 99.9% | 94.1% | 55.0% | 54.0% | 63.1% | 66.2% | 62.3% |
| **Field model, Mahalanobis-L2** | 100% | 98.3% | 85.0% | 92.3% | 63.1% | 63.8% | **62.7%** |

The last column is the share of all field photos where the user gets a correct answer. The week-8
service said "uncertain" to 99% of field photos, so it gave a correct answer for 2 of 236 photos.
The field model answers 98% of them and is right on 63% of all field photos.

The deployed threshold is `-2342.3` (the week-8 threshold was `-1027.0`).

## What got worse, and why

- **Weaker rejection of non-leaf images:** 85% of synthetic images and 92% of CIFAR-10 images
  are rejected, down from 100%.
  - The detector still *separates* them almost perfectly: Mahalanobis AUROC is 0.9995 vs synthetic
    and 0.9998 vs CIFAR-10, better than week 8.
  - The problem is the threshold. Field photos are far more varied than lab photos, so keeping
    95% of field val needs a threshold 2.9x looser than PlantVillage val alone (-2342 vs -813),
    and that lets some junk through.
  - A stricter threshold for field photos (for example 90% instead of 95%) would trade some
    field coverage for better junk rejection, without retraining.
- **The OOD score no longer says much about correctness on field photos:** accuracy on accepted
  photos (63.8%) is barely above accuracy on all photos (63.1%).
  - The detector answers "is this a leaf photo like the training data?". It does not answer
    "will the classifier be right?".
  - With 63% accuracy on what it accepts, the service needs a second signal, such as a
    confidence floor or top-3 answers, before it can be trusted for field use.
- **INT8 cost on field photos:** INT8 gets 63.1% vs 64.8% for PyTorch FP32 on PlantDoc test
  (4 of 236 photos). On PlantVillage the cost is 0.2 points.
  - Calibration used 8 images per class from each val set.
  - Quantization hurts more on the harder, more varied images.

## Caveats

- These numbers come from one seed and a 236-image field test set, so treat about ±5 points as noise.
- PlantDoc train and test come from the same web-scraped collection. Real farmer photos may differ again.
- Deployed to the Space on 2026-12-08 (`0.4.0-int8-ood-field`). The trade-off chosen: answer
  field photos and be right about 2 times in 3, instead of almost never answering (week 8).
  Smoke test on the live Space: a PlantVillage and a PlantDoc late-blight photo were answered
  correctly; random noise and a plain blue image were `uncertain`; the synthetic drawn leaf from
  the load test was *accepted* (score -2197 vs threshold -2342), one of the junk inputs the looser
  threshold lets through.
