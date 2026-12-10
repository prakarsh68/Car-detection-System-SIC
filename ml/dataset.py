"""PyTorch Dataset for car detection (one box + car/no-car label per image).

Every image is converted to RGB, resized to img_size x img_size and normalised with the
ImageNet mean/std. Boxes are returned as (x1, y1, x2, y2) in 0-1 coordinates of the
resized image. Negatives get a zero box and has_car = 0.

Training augmentation (boxes are transformed together with the image):
    - random crop that keeps the whole car (zoom in / shift)
    - random zoom out onto a padded canvas (smaller car, shift)
    - horizontal flip
    - colour jitter and occasional grayscale
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_FILL = tuple(int(255 * m) for m in IMAGENET_MEAN)


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image and convert it to RGB (some Stanford Cars images are grayscale)."""
    with Image.open(path) as img:
        return img.convert("RGB")


def preprocess(img: Image.Image, img_size: int = 224) -> torch.Tensor:
    """Resize (stretch) to img_size x img_size and normalise. Used for training and inference."""
    img = img.resize((img_size, img_size), Image.BILINEAR)
    return TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)


# --------------------------------------------------------------------------- augmentation
def random_crop_keep_box(img, box, min_scale=0.6):
    """Crop a random region. With a box, the crop always contains the whole box."""
    w, h = img.size
    if box is None:
        s = random.uniform(min_scale, 1.0)
        cw, ch = max(1, int(w * s)), max(1, int(h * s))
        cx1, cy1 = random.uniform(0, w - cw), random.uniform(0, h - ch)
        return img.crop((cx1, cy1, cx1 + cw, cy1 + ch)), None
    x1, y1, x2, y2 = box
    cx1, cy1 = random.uniform(0, max(0.0, x1)), random.uniform(0, max(0.0, y1))
    cx2, cy2 = random.uniform(min(w, x2), w), random.uniform(min(h, y2), h)
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return img, box
    img = img.crop((int(cx1), int(cy1), int(round(cx2)), int(round(cy2))))
    ox, oy = int(cx1), int(cy1)
    return img, [x1 - ox, y1 - oy, x2 - ox, y2 - oy]


def random_zoom_out(img, box, max_ratio=1.6):
    """Place the image on a larger mean-coloured canvas so the car becomes smaller."""
    w, h = img.size
    r = random.uniform(1.0, max_ratio)
    nw, nh = int(w * r), int(h * r)
    ox, oy = random.randint(0, nw - w), random.randint(0, nh - h)
    canvas = Image.new("RGB", (nw, nh), _FILL)
    canvas.paste(img, (ox, oy))
    if box is not None:
        box = [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]
    return canvas, box


def hflip(img, box):
    w = img.size[0]
    img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if box is not None:
        box = [w - box[2], box[1], w - box[0], box[3]]
    return img, box


class TrainAugment:
    def __init__(self, p_crop=0.5, p_zoom_out=0.3, p_flip=0.5):
        self.p_crop, self.p_zoom_out, self.p_flip = p_crop, p_zoom_out, p_flip
        self.color = T.Compose([T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomGrayscale(p=0.05)])

    def __call__(self, img, box):
        if random.random() < self.p_crop:
            img, box = random_crop_keep_box(img, box)
        elif random.random() < self.p_zoom_out:
            img, box = random_zoom_out(img, box)
        if random.random() < self.p_flip:
            img, box = hflip(img, box)
        return self.color(img), box


# --------------------------------------------------------------------------- dataset
class CarDetectionDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path,
        split: str,
        img_size: int = 224,
        train: bool = False,
        limit: int | None = None,
        seed: int = 0,
    ):
        df = pd.read_csv(csv_path)
        df = df[df["split"] == split].reset_index(drop=True)
        if limit is not None and limit < len(df):
            df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"split '{split}' in {csv_path} is empty")
        self.df = df
        self.root = Path(data_root)
        self.img_size = img_size
        self.augment = TrainAugment() if train else None

    def __len__(self) -> int:
        return len(self.df)

    @property
    def has_car(self) -> torch.Tensor:
        return torch.tensor(self.df["has_car"].values, dtype=torch.float32)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = load_rgb(self.root / row["filename"])
        has_car = int(row["has_car"])
        box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if has_car else None

        if self.augment is not None:
            img, box = self.augment(img, box)

        w, h = img.size
        if box is not None:
            norm = torch.tensor([box[0] / w, box[1] / h, box[2] / w, box[3] / h], dtype=torch.float32)
            norm = norm.clamp(0.0, 1.0)
        else:
            norm = torch.zeros(4, dtype=torch.float32)
        return preprocess(img, self.img_size), norm, torch.tensor(float(has_car))
