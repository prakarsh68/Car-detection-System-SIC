# Car Detection with a CNN on the Stanford Cars Dataset

Upload a photo. The app decides whether it contains a **car** and, if it does, returns the
car's **bounding box** and a **cropped image** of it. If there is no car it says so instead
of drawing a meaningless box.

The model is a pretrained **MobileNetV2** feature extractor with two custom heads: a
bounding-box regression head and an objectness ("car present") head. It is served by a
**FastAPI** backend and used through a **React (Vite)** frontend.

```
React app (Vite) --POST /predict (image)-->  FastAPI backend  -->  PyTorch model
      ^                                                            (MobileNetV2 + custom heads)
      +---- JSON: car_detected, confidence, box, cropped image <------+
```

## Results

Test set: the official Stanford Cars test split (8,041 car images) + 150 "no car" background
patches. Trained on one laptop RTX 5050 GPU in about 36 minutes (10 + 15 epochs).

| Metric (test set) | Target | Result |
|---|---|---|
| Mean IoU (car images) | ≥ 0.85 | **0.890** (median 0.914) |
| Detection accuracy, IoU ≥ 0.5 | | 99.23% |
| Detection accuracy, IoU ≥ 0.75 | | 93.67% |
| Car / no-car accuracy | ≥ 97% | **99.90%** |
| Precision / recall / F1 (car) | | 0.9999 / 0.9991 / 0.9995 |
| No-car images rejected (specificity) | | 99.33% (149 / 150) |

Confusion matrix at threshold 0.5: 8,034 cars found, 7 cars missed, 149 no-car patches rejected,
1 false alarm. Only 150 test images have no car, and they are background patches from car photos,
so the no-car figures are a rough estimate; see [Limitations](#limitations).

## Repository layout

```
ml/
  data/                 Stanford Cars + negatives (not committed to git)
  prepare_data.py       .mat annotations -> data/labels.csv + train/val/test splits
  dataset.py            PyTorch Dataset + augmentations (box-aware)
  model.py              MobileNetV2 + box head + objectness head, loss, IoU
  train.py              two-stage training -> models/best.pt, models/history.json
  evaluate.py           metrics, confusion matrix, training curves, sample predictions
  models/best.pt        trained weights (not committed; download from Colab)
  tests/                pipeline tests on a tiny generated dataset
backend/
  main.py               FastAPI app (/predict, /health)
  inference.py          load model once, preprocess, predict, crop
  tests/                API tests
frontend/
  src/App.jsx, api.js   app state (idle / uploading / result / no car / error)
  src/components/       UploadZone, ResultCanvas, CropView, PredictionCard
notebooks/
  train_colab.ipynb     download data, train and evaluate on a free Colab GPU
docs/
  REPORT.md             project report
```

## 1. Get the data

Download Stanford Cars (16,185 images, one box each) from Kaggle, for example the
"Stanford Car Dataset by classes folder" copy, and unzip it, e.g. into `Stanford Dataset/` at
the repo root (this folder is git-ignored). Both common layouts are supported and found
automatically:

- **by classes folder:** `anno_train.csv`, `anno_test.csv`, `car_data/car_data/train/<model>/*.jpg`,
  `car_data/car_data/test/<model>/*.jpg`
- **devkit:** `cars_train/`, `cars_test/`, `cars_train_annos.mat`, `cars_test_annos_withlabels.mat`

Every Stanford Cars image contains a car, so the "no car" examples are **background patches cut
from the same photos** (areas that do not touch the car's box):

```bash
cd ml
pip install -r requirements.txt
python prepare_data.py --data-root "../Stanford Dataset" --background-negatives 1500 --visual-check 20
```

This writes `labels.csv` (`filename, has_car, x1, y1, x2, y2, split`) into the data folder, the
patches into `background_negatives/`, and `results/label_check.png` with the boxes drawn on
20 random images (plus a few negatives) so you can confirm they line up. Splits:
**train** = 90% of the official training set + 80% of the negatives; **val** = the other 10% +
10% of the negatives; **test** = the official test set + the remaining 10%. Patches are always
cut from images of the same split.

Optionally, add real non-car photos (e.g. Caltech-101 without vehicle categories) with
`--neg-dir path/to/folder`. If auto-discovery fails, pass `--train-dir`, `--test-dir`,
`--train-annos` and `--test-annos` explicitly.

## 2. Train the model

**Recommended: Google Colab (free GPU, roughly 30–60 min).** Zip your prepared
`Stanford Dataset` folder (it now contains `labels.csv` and `background_negatives/`), upload
the zip to a `car-detector` folder in Google Drive, then open
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab, select a T4 GPU and run
all cells. It trains, evaluates and saves `best.pt` and `results.zip` back to that Drive
folder. Put `best.pt` in `ml/models/`.

**Locally** (works on CPU, but slowly):

```bash
cd ml
python train.py --data-root "../Stanford Dataset"      # stage 1: 10 epochs, stage 2: 15 epochs
python evaluate.py --data-root "../Stanford Dataset"   # writes results/
```

Training details:

- Input 224 × 224 RGB, ImageNet normalisation. Images are **letterboxed** (aspect ratio kept,
  padded with the mean colour), so portrait photos are not squashed (`--resize stretch` for the
  old behaviour).
- Augmentation (train only): the car **pasted onto a "no car" background** at a random small
  size and position, crop that keeps the whole car, zoom-out to varied shapes, horizontal flip
  (box flipped too), colour jitter, occasional grayscale, and **random erasing** of small
  rectangles (partly hidden cars).
- Loss: `BCE(objectness) + λ · (Smooth-L1 + GIoU)(box)`, λ = 2. The box loss uses only images
  with a car; negatives are up-weighted in the BCE to balance ~7,300 cars against ~1,200 negatives.
- Stage 1: backbone frozen, heads trained with AdamW, lr 1e-3, 10 epochs.
- Stage 2: last 6 of 19 MobileNetV2 blocks unfrozen, lr 1e-4, 15 epochs, cosine schedule.
- The checkpoint with the best validation mean IoU is saved to `models/best.pt`; per-epoch
  loss, IoU and objectness accuracy go to `models/history.json` / `history.csv`.

Useful options: `--batch-size`, `--unfreeze-blocks`, `--lambda-box`, `--limit N` (quick run on
N images per split), `--device cpu|cuda|mps`. Run `python train.py -h` for all of them.

`evaluate.py` writes to `ml/results/`: `metrics.json`, `results.md` (tables),
`training_curves.png`, `confusion_matrix.png`, `test_predictions.png` (predicted vs. true box),
`rejected_negatives.png` and `errors.png`.

## 3. Run the backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --port 8000
```

- `GET /health` → `{"status": "ok", "model_loaded": true, ...}`
- `POST /predict` (multipart field `file`, JPEG/PNG/WebP/BMP, ≤ 10 MB):

```json
{ "car_detected": true, "confidence": 0.97,
  "box": {"x1": 34, "y1": 50, "x2": 410, "y2": 280},
  "image_size": {"width": 450, "height": 300},
  "crop": "data:image/png;base64,..." }
```

  Below the threshold the answer is just `{"car_detected": false, "confidence": 0.08}`.

Settings (environment variables): `MODEL_PATH` (default `../ml/models/best.pt`),
`CONF_THRESHOLD` (default 0.5), `CORS_ORIGINS` (default `http://localhost:5173`),
`MAX_UPLOAD_MB` (default 10). Interactive docs: http://localhost:8000/docs.

## 4. Run the frontend

```bash
cd frontend
cp .env.example .env        # VITE_API_URL=http://localhost:8000
npm install
npm run dev                 # http://localhost:5173
```

## Tests

```bash
cd ml && python -m pytest -q tests          # prepare -> dataset -> train -> evaluate on a generated dataset
cd backend && python -m pytest -q tests     # API, upload checks, EXIF rotation, missing model
```

The tests generate a tiny synthetic dataset in the Stanford Cars layout, so they need no
downloads and no trained weights.

## Limitations

- At most **one car per image**: with several cars the model boxes one of them or draws one
  box around several. A multi-object detector (SSD, YOLO, Faster R-CNN) trained on data with
  several labelled cars per image would fix this.
- Stanford Cars photos mostly show one large, clearly visible car, so very small, distant or
  heavily hidden cars may be missed.
- The "no car" examples are background patches from the same car photos (roads, sky,
  showrooms), so the objectness head has never seen people, animals, food, etc. Such images
  can still be misjudged; adding real non-car photos with `--neg-dir` would help. A patch can
  also occasionally contain part of another car in the background.

Possible extensions: Grad-CAM heatmap, a third head for make/model (196 classes), Docker Compose.

## References

J. Krause, M. Stark, J. Deng, L. Fei-Fei. *3D Object Representations for Fine-Grained
Categorization.* 4th IEEE Workshop on 3D Representation and Recognition (3dRR-13), 2013.
