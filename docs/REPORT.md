# Project report: Car Detection with a CNN on the Stanford Cars Dataset

> The figures referred to below are in `ml/results/` after running `evaluate.py`.
> Sections still marked **TODO** need your own screenshots and manual test notes.

## 1. Problem statement

Given a single image, decide whether it contains a car. If it does, return the car's
location as a bounding box and a cropped image of it; if it does not, say so instead of
drawing a box. The task combines **binary classification** (car present or not) with
**single-object localization** (box regression).

## 2. Dataset

| | Images | Source |
|---|---|---|
| Stanford Cars, official training set | 8,144 | Krause et al., 2013 (Kaggle "by classes folder" copy) |
| Stanford Cars, official test set | 8,041 | same |
| "No car" background patches | 1,500 | cut from the same Stanford Cars photos |

Each Stanford Cars image has exactly one box (x1, y1, x2, y2; 1-based and inclusive in
`anno_train.csv` / `anno_test.csv`, converted to 0-based pixel edges). The 196 make/model
labels are not used.

Every Stanford Cars image contains a car, so the "no car" examples the objectness head needs
were made from the dataset itself: for 1,500 images, a patch is cut from the background
(left, right, above or below the car, with a 2% margin, at least 64 px on each side and an
aspect ratio of at most 2:1) so that it never overlaps the labelled box. Patches are cut only
from images of the same split, so no test photo contributes to training.

| Split | Car images | No-car patches | Total |
|---|---|---|---|
| Train | 7,330 (90% of official train) | 1,200 | 8,530 |
| Validation | 814 (10% of official train) | 150 | 964 |
| Test | 8,041 (official test) | 150 | 8,191 |

The labels were checked visually by drawing the boxes on 20 random images
(`results/label_check.png`).

## 3. Architecture

```
Input 224 x 224 x 3 (ImageNet mean/std)
MobileNetV2 backbone (ImageNet weights) -> 7 x 7 x 1280
Global average pooling                  -> 1280
Dense 256 -> ReLU -> Dropout 0.3        (custom)
 +- Box head:        Dense 4 -> Sigmoid  (x1, y1, x2, y2 in 0-1)
 +- Objectness head: Dense 1 -> Sigmoid  (P(car))
```

About 2.6 M parameters in total; the custom part has ~330 K. The box head is initialised to
a centred box covering 80% of the image, so the GIoU loss has a useful gradient from the
first step. Coordinates are sorted (x1 ≤ x2, y1 ≤ y2) before the loss and at inference.

## 4. Training procedure

- **Loss:** `BCE(objectness) + λ · (Smooth-L1 + GIoU)`, λ = 2. The box terms are computed only
  on images that contain a car. Negatives are weighted by `n_pos / n_neg` in the BCE to
  offset the ~6:1 class imbalance.
- **Augmentation (training only):** random crop that always contains the whole car
  (zoom in / shift), zoom-out onto a padded canvas (smaller car), horizontal flip with the box
  mirrored, colour jitter, 5% grayscale. All images are converted to RGB.
- **Stage 1:** backbone frozen (its BatchNorm statistics kept), heads trained with AdamW,
  lr 1e-3, 10 epochs, warm-up + cosine schedule.
- **Stage 2:** last 6 of the 19 MobileNetV2 blocks unfrozen, lr 1e-4, 15 epochs.
- Batch size 64, mixed precision on GPU. Model selection: best validation mean IoU.

Training ran on a laptop NVIDIA GeForce RTX 5050 (PyTorch with CUDA, mixed precision) and took
about 36 minutes: roughly 75–80 s per epoch. With the backbone frozen, validation mean IoU
rose from 0.763 to 0.804. Fine-tuning then raised it to 0.890 by the last epoch, still improving
slowly. Validation scores stayed slightly above training scores throughout, because training
images are augmented and pass through dropout; there is no sign of overfitting. The best
checkpoint (epoch 25) is `models/best.pt`.

| Epoch | Stage | Val loss | Val mean IoU | Val IoU ≥ 0.5 | Val objectness acc. |
|---|---|---|---|---|---|
| 1 | heads only | 0.533 | 0.763 | 95.8% | 97.9% |
| 10 | heads only | 0.389 | 0.804 | 97.4% | 99.9% |
| 11 | fine-tuning | 0.367 | 0.821 | 98.2% | 99.3% |
| 15 | fine-tuning | 0.251 | 0.871 | 99.3% | 99.8% |
| 25 | fine-tuning | 0.209 | **0.890** | 99.8% | 100% |

See `results/training_curves.png`.

## 5. Results

Test set: 8,191 images (8,041 with a car, 150 without). Objectness threshold 0.5.

| Metric (test set) | Target | Result |
|---|---|---|
| Mean IoU | ≥ 0.85 | **0.8899** |
| Median IoU | | 0.9138 |
| Detection accuracy (IoU ≥ 0.5) | | 99.23% |
| Detection accuracy (IoU ≥ 0.75) | | 93.67% |
| Car / no-car accuracy | ≥ 97% | **99.90%** |
| Precision | | 0.9999 |
| Recall | | 0.9991 |
| F1 | | 0.9995 |
| Specificity (no-car images rejected) | | 99.33% |

| | predicted no car | predicted car |
|---|---|---|
| **actual no car** | 149 | 1 |
| **actual car** | 7 | 8,034 |

Both targets of the project plan are met. Test results (mean IoU 0.890) equal the validation
results, so the model generalises to the unseen official test split.

Figures: `confusion_matrix.png`, `test_predictions.png` (green = true box, red = predicted),
`rejected_negatives.png`, `errors.png`.

**Discussion.** Localization is very reliable: 99.2% of boxes overlap the true box by at least
half, and 93.7% by at least three quarters. The no-car figures need care. Only 150 test
images have no car, so one error moves specificity by 0.7 percentage points. These images are
background patches from car photos, which are easier to tell apart from car photos than
arbitrary non-car images, so the 99.3% is an optimistic estimate for real-world photos. The
manual tests below check this. With only 7 missed cars and 1 false alarm, the threshold of
0.5 is a reasonable default.

**TODO:** look at `errors.png` and describe the typical failures (for example cars cut off by
the frame, unusual viewpoints, very dark images).

## 6. Application

- **Backend (FastAPI):** loads `best.pt` once at start-up; `POST /predict` checks file type
  and size (≤ 10 MB), applies the EXIF orientation of phone photos, runs the model, converts
  the 0-1 box to pixel coordinates of the original image and returns the box and a PNG crop.
  `GET /health` reports whether the model is loaded.
- **Frontend (React + Vite):** drag-and-drop upload, the image with the box and "Car 97%"
  label drawn on a canvas, the cropped car, a confidence bar and the coordinates. States:
  idle, uploading, result, no car, error.

**TODO:** screenshots of a detected car and a rejected non-car image; results of the manual
tests (internet car photos, non-car photos, partly visible car, very small car, grayscale
image, two cars in one photo).

## 7. Limitations and future work

- Predicts **at most one car per image**; with several cars it boxes one or draws one box
  around several. Future work: a multi-object detector (SSD, YOLO, Faster R-CNN) trained on a
  dataset with several labelled cars per image.
- Global average pooling discards most spatial detail, which limits box precision; a head on
  the 7 × 7 feature map (or an anchor-free detector) would localise better.
- Stanford Cars photos mostly show one large, centred car, so small, distant or occluded cars
  may be missed.
- The objectness head only knows the negatives it saw; unusual non-car images can still be
  misjudged. More varied negatives (street scenes without cars, trucks, buses) would help.
- Extensions: Grad-CAM heatmaps for explainability, a third head for make/model (196
  classes), Docker Compose deployment.
