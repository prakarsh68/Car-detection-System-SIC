"""API tests with a randomly initialised checkpoint (no trained weights needed)."""

import base64
import importlib
import io
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND.parent / "ml"))

from model import CarDetector  # noqa: E402


def image_bytes(fmt="JPEG", size=(450, 300), mode="RGB", exif_rotate=False):
    img = Image.new(mode, size, 128)
    buf = io.BytesIO()
    if exif_rotate:
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 degrees
        img.save(buf, format=fmt, exif=exif)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "best.pt"
    torch.manual_seed(0)
    torch.save({"model": CarDetector(pretrained=False).state_dict(),
                "config": {"img_size": 224, "hidden": 256, "dropout": 0.3, "threshold": 0.5}, "epoch": 1}, path)
    return path


@pytest.fixture
def client(checkpoint, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    import main
    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_car(client):
    client.app.state.detector.threshold = 0.0  # random model: force a detection
    r = client.post("/predict", files={"file": ("car.jpg", image_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["car_detected"] is True and 0 <= body["confidence"] <= 1
    assert body["image_size"] == {"width": 450, "height": 300}
    b = body["box"]
    assert 0 <= b["x1"] < b["x2"] <= 450 and 0 <= b["y1"] < b["y2"] <= 300
    assert body["crop"].startswith("data:image/png;base64,")
    crop = Image.open(io.BytesIO(base64.b64decode(body["crop"].split(",", 1)[1])))
    assert crop.size == (b["x2"] - b["x1"], b["y2"] - b["y1"])


def test_predict_no_car(client):
    client.app.state.detector.threshold = 1.01
    r = client.post("/predict", files={"file": ("x.png", image_bytes("PNG"), "image/png")})
    assert r.status_code == 200
    assert set(r.json()) == {"car_detected", "confidence"} and r.json()["car_detected"] is False


def test_grayscale_and_exif(client):
    client.app.state.detector.threshold = 0.0
    r = client.post("/predict", files={"file": ("g.png", image_bytes("PNG", mode="L"), "image/png")})
    assert r.status_code == 200 and r.json()["car_detected"]
    r = client.post("/predict", files={"file": ("p.jpg", image_bytes(exif_rotate=True), "image/jpeg")})
    assert r.json()["image_size"] == {"width": 300, "height": 450}  # EXIF orientation applied


def test_rejects_bad_uploads(client):
    assert client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 400
    big = b"\xff" * (1024 * 1024 + 10)
    assert client.post("/predict", files={"file": ("a.jpg", big, "image/jpeg")}).status_code == 413
    gif = io.BytesIO()
    Image.new("RGB", (10, 10)).save(gif, format="GIF")
    assert client.post("/predict", files={"file": ("a.jpg", gif.getvalue(), "image/jpeg")}).status_code == 415


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    import main
    importlib.reload(main)
    with TestClient(main.app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        r = c.post("/predict", files={"file": ("car.jpg", image_bytes(), "image/jpeg")})
        assert r.status_code == 503


def test_letterbox_checkpoint_portrait_image(tmp_path, monkeypatch):
    path = tmp_path / "lb.pt"
    torch.save({"model": CarDetector(pretrained=False).state_dict(),
                "config": {"img_size": 224, "resize": "letterbox", "threshold": 0.0}, "epoch": 1}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    import main
    importlib.reload(main)
    with TestClient(main.app) as c:
        assert c.app.state.detector.resize == "letterbox"
        r = c.post("/predict", files={"file": ("p.jpg", image_bytes(size=(300, 600)), "image/jpeg")})
        body = r.json()
        assert body["image_size"] == {"width": 300, "height": 600}
        b = body["box"]
        assert 0 <= b["x1"] < b["x2"] <= 300 and 0 <= b["y1"] < b["y2"] <= 600
