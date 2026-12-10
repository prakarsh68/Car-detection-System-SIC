"""FastAPI backend for the car detector.

    POST /predict   multipart/form-data with an image file  -> detection JSON
    GET  /health    reports whether the model is loaded

Environment variables:
    MODEL_PATH       path to best.pt (default: ../ml/models/best.pt)
    CONF_THRESHOLD   objectness threshold (default: the value stored in the checkpoint, 0.5)
    CORS_ORIGINS     comma-separated allowed origins (default: Vite dev server on 5173)
    MAX_UPLOAD_MB    maximum upload size in MB (default: 10)

Run:
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from inference import DEFAULT_MODEL_PATH, CarDetectorService

log = logging.getLogger("car-detector")

MODEL_PATH = os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))
THRESHOLD = float(os.environ["CONF_THRESHOLD"]) if os.environ.get("CONF_THRESHOLD") else None
MAX_UPLOAD_BYTES = int(float(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
CORS_ORIGINS = [o.strip() for o in os.environ.get(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "MPO"}  # MPO = multi-picture JPEG from some cameras
Image.MAX_IMAGE_PIXELS = 50_000_000  # refuse decompression bombs


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = None
    app.state.load_error = None
    try:
        app.state.detector = CarDetectorService(MODEL_PATH, threshold=THRESHOLD)
        log.info("model loaded from %s", MODEL_PATH)
    except Exception as exc:  # keep the server up so /health can report the problem
        app.state.load_error = f"{type(exc).__name__}: {exc}"
        log.error("could not load model from %s: %s", MODEL_PATH, exc)
    yield


app = FastAPI(title="Car Detector API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    det = app.state.detector
    body = {"status": "ok" if det else "model_not_loaded", "model_loaded": det is not None}
    if det:
        body.update({"model_path": str(det.model_path), "threshold": det.threshold, "device": str(det.device),
                     "checkpoint_epoch": det.epoch})
    else:
        body["error"] = app.state.load_error
    return body


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    det = app.state.detector
    if det is None:
        raise HTTPException(503, "Model is not loaded. Check GET /health.")
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported file type '{file.content_type}'. Use JPEG, PNG, WebP or BMP.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
        if fmt not in ALLOWED_FORMATS:
            raise HTTPException(415, f"Unsupported image format '{fmt}'.")
        img = det.load_image(data)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        raise HTTPException(400, "The file could not be read as an image.")

    return await run_in_threadpool(det.predict, img)
