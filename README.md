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

> Fill this table in from `ml/results/results.md` after training (see [Training](#2-train-the-model)).

| Metric (test set) | Target | Result |
|---|---|---|
| Mean IoU (car images) | ≥ 0.85 | – |
| Detection accuracy, IoU ≥ 0.5 | | – |
| Detection accuracy, IoU ≥ 0.75 | | – |
| Car / no-car accuracy | ≥ 97% | – |
| Precision / recall / F1 (car) | | – |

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

| Data | Where | Notes |
|---|---|---|
| Stanford Cars (16,185 images, one box each) | Kaggle copy that includes the devkit, e.g. `eduardo4jesus/stanford-cars-dataset` | The original Stanford download page is usually offline. You need the images plus `cars_train_annos.mat` and `cars_test_annos_withlabels.mat` (or `cars_test_annos.mat`, which has the same boxes). |
| Negatives (≈1,500 images without cars) | Caltech-101, e.g. Kaggle `imbikramsaha/caltech-101` | Vehicle categories (`car_side`, `Motorbikes`, `airplanes`, ships, …) and `BACKGROUND_Google` are excluded automatically. |

Unzip everything anywhere under `ml/data/`. `prepare_data.py` finds the files by name, so the
exact folder layout does not matter:

```bash
cd ml
pip install -r requirements.txt
python prepare_data.py --data-root data --visual-check 20
```

This writes `data/labels.csv` (`filename, has_car, x1, y1, x2, y2, split`) and
`results/label_check.png` with the boxes drawn on 20 random images so you can confirm they
line up. Splits: **train** = 90% of the official training set + 80% of the negatives;
**val** = the other 10% + 10% of the negatives; **test** = the official test set + the
remaining 10% of the negatives. If auto-discovery fails, pass `--train-dir`, `--test-dir`,
`--train-annos`, `--test-annos` and `--neg-dir` explicitly.

## 2. Train the model

**Recommended: Google Colab (free GPU, ~30–45 min).** Open
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab, select a T4 GPU and run
all cells. It downloads the data with your Kaggle API token, prepares the splits, trains,
evaluates and lets you download `best.pt` and the results. Put `best.pt` in `ml/models/`.

**Locally** (works on CPU, but slowly):

```bash
cd ml
python train.py --data-root data            # stage 1: 10 epochs, stage 2: 15 epochs
python evaluate.py --data-root data         # writes results/
```

Training details:

- Input 224 × 224 RGB, ImageNet normalisation. Augmentation (train only): crop that keeps the
  whole car, zoom-out, horizontal flip (box flipped too), colour jitter, occasional grayscale.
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
- The objectness head only knows the negatives it was trained on; unusual non-car images
  (e.g. trucks, toy cars, car-like objects) can still be misjudged.

Possible extensions: Grad-CAM heatmap, a third head for make/model (196 classes), Docker Compose.

## References

J. Krause, M. Stark, J. Deng, L. Fei-Fei. *3D Object Representations for Fine-Grained
Categorization.* 4th IEEE Workshop on 3D Representation and Recognition (3dRR-13), 2013.
