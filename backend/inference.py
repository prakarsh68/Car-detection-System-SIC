"""Load the trained model once and run predictions on PIL images."""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps

# The model definition and preprocessing live in ml/ so training and serving share one copy.
ML_DIR = Path(os.environ.get("ML_DIR", Path(__file__).resolve().parent.parent / "ml"))
sys.path.insert(0, str(ML_DIR))

from dataset import box_from_unit, preprocess  # noqa: E402
from model import build_model_from_checkpoint, decode_boxes  # noqa: E402

DEFAULT_MODEL_PATH = ML_DIR / "models" / "best.pt"


class CarDetectorService:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, threshold: float | None = None,
                 device: str | None = None):
        self.model_path = Path(model_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.config = ckpt.get("config", {})
        self.img_size = int(self.config.get("img_size", 224))
        # Checkpoints from before letterboxing was added were trained with stretching.
        self.resize = self.config.get("resize", "stretch")
        self.threshold = float(threshold if threshold is not None else self.config.get("threshold", 0.5))
        self.model = build_model_from_checkpoint(ckpt).to(self.device)
        self.epoch = ckpt.get("epoch")
        torch.set_grad_enabled(False)

    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        """Decode bytes to an upright RGB image (applies the EXIF orientation of phone photos)."""
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")

    @torch.inference_mode()
    def predict(self, img: Image.Image) -> dict:
        w, h = img.size
        x = preprocess(img, self.img_size, self.resize).unsqueeze(0).to(self.device)
        boxes, obj_logits = self.model(x)
        confidence = float(torch.sigmoid(obj_logits)[0])
        result = {"car_detected": confidence >= self.threshold, "confidence": round(confidence, 4)}
        if not result["car_detected"]:
            return result

        # 0-1 coordinates of the model input -> pixel coordinates of the original image
        b = decode_boxes(boxes.float())[0].clamp(0, 1).tolist()
        x1, y1, x2, y2 = (int(round(v)) for v in box_from_unit(b, w, h, self.img_size, self.resize))
        x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
        x2, y2 = min(x2, w), min(y2, h)
        x1, y1 = min(x1, x2 - 1), min(y1, y2 - 1)

        result["box"] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
        result["image_size"] = {"width": w, "height": h}
        result["crop"] = to_data_url(img.crop((x1, y1, x2, y2)))
        return result


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
