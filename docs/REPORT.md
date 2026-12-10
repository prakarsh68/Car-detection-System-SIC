# Project report: Car Detection with a CNN on the Stanford Cars Dataset

> Sections marked **TODO** need the numbers and figures from your training run
> (`ml/results/`). Everything else describes the system as built.

## 1. Problem statement

Given a single image, decide whether it contains a car. If it does, return the car's
location as a bounding box and a cropped image of it; if it does not, say so instead of
drawing a box. The task combines **binary classification** (car present or not) with
**single-object localization** (box regression).

## 2. Dataset

| | Images | Source |
|---|---|---|
| Stanford Cars, official training set | 8,144 | Krause et al., 2013 (Kaggle copy with devkit) |
| Stanford Cars, official test set | 8,041 | same |
| Negatives (no car) | ~1,500 | Caltech-101, non-vehicle categories |

Each Stanford Cars image has exactly one box (`bbox_x1, bbox_y1, bbox_x2, bbox_y2`, 1-based
and inclusive in the `.mat` files; converted to 0-based pixel edges). The 196 make/model
labels are not used. Caltech-101 categories that show vehicles (`car_side`, `Motorbikes`,
`airplanes`, `ferry`, `helicopter`, `ketch`, `schooner`, `wheelchair`) and the random
`BACKGROUND_Google` images are excluded; negatives are sampled evenly across the remaining
categories.

| Split | Car images | No-car images |
|---|---|---|
| Train | 90% of official train (~7,330) | 80% of negatives (~1,200) |
| Validation | 10% of official train (~814) | 10% (~150) |
| Test | official test (8,041) | 10% (~150) |

**TODO:** replace with the exact counts printed by `prepare_data.py`, and include
`results/label_check.png`.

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

**TODO:** hardware used and training time; include `results/training_curves.png`.

## 5. Results

**TODO:** copy the tables from `results/results.md`.

| Metric (test set) | Target | Result |
|---|---|---|
| Mean IoU | ≥ 0.85 | |
| IoU ≥ 0.5 | | |
| IoU ≥ 0.75 | | |
| Car / no-car accuracy | ≥ 97% | |
| Precision / Recall / F1 | | |

Figures: `confusion_matrix.png`, `test_predictions.png` (green = true box, red = predicted),
`rejected_negatives.png`, `errors.png`.

**TODO:** short discussion: where does it fail (see `errors.png`)? Is the threshold of 0.5
a good trade-off between missed cars and false alarms?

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
