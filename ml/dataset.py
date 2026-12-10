"""PyTorch Dataset for car detection (one box + car/no-car label per image).

Every image is converted to RGB and resized to img_size x img_size, then normalised with
the ImageNet mean/std. Two resize modes:

    letterbox (default): keep the aspect ratio and pad to a square with the mean colour,
                         so portrait photos are not squashed
    stretch:             resize straight to the square (used by older checkpoints)

Boxes are returned as (x1, y1, x2, y2) in 0-1 coordinates of the square model input.
Use box_to_unit / box_from_unit to convert between pixels of the original image and
these coordinates. Negatives get a zero box and has_car = 0.

Training augmentation (boxes are transformed together with the image):
    - paste the car onto a "no car" background at a random size and place (small cars)
    - random crop that keeps the whole car (zoom in / shift)
    - random zoom out onto a padded canvas of varied shape (smaller car, other framings)
    - horizontal flip
    - colour jitter, occasional grayscale
    - blur and lower contrast (rain, fog, low-quality photos)
    - a piece of a real "no car" photo pasted over part of the car (leaves, people, objects)
    - random erasing of small rectangles (partly hidden cars)
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_FILL = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)
RESIZE_MODES = ("letterbox", "stretch")


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image and convert it to RGB (some Stanford Cars images are grayscale)."""
    with Image.open(path) as img:
        return img.convert("RGB")


# --------------------------------------------------------------------------- resizing
def resize_params(w: int, h: int, size: int, mode: str = "letterbox"):
    """Return (scale_x, scale_y, pad_x, pad_y) that map original pixels to model-input pixels."""
    if mode == "stretch":
        return size / w, size / h, 0, 0
    if mode != "letterbox":
        raise ValueError(f"unknown resize mode {mode!r}")
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    return nw / w, nh / h, (size - nw) // 2, (size - nh) // 2


def preprocess(img: Image.Image, img_size: int = 224, mode: str = "letterbox") -> torch.Tensor:
    """Resize to img_size x img_size (letterbox or stretch) and normalise. Used for training and inference."""
    w, h = img.size
    sx, sy, px, py = resize_params(w, h, img_size, mode)
    resized = img.resize((max(1, round(w * sx)), max(1, round(h * sy))), Image.BILINEAR)
    if mode == "letterbox":
        canvas = Image.new("RGB", (img_size, img_size), _FILL)
        canvas.paste(resized, (px, py))
        resized = canvas
    return TF.normalize(TF.to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD)


def box_to_unit(box, w: int, h: int, size: int = 224, mode: str = "letterbox") -> list[float]:
    """Pixel box of a w x h image -> 0-1 box in the model input."""
    sx, sy, px, py = resize_params(w, h, size, mode)
    x1, y1, x2, y2 = box
    return [(x1 * sx + px) / size, (y1 * sy + py) / size, (x2 * sx + px) / size, (y2 * sy + py) / size]


def box_from_unit(box, w: int, h: int, size: int = 224, mode: str = "letterbox") -> list[float]:
    """0-1 box in the model input -> pixel box of the w x h image, clipped to the image."""
    sx, sy, px, py = resize_params(w, h, size, mode)
    x1, y1, x2, y2 = (float(v) * size for v in box)
    out = [(x1 - px) / sx, (y1 - py) / sy, (x2 - px) / sx, (y2 - py) / sy]
    return [min(max(out[0], 0.0), w), min(max(out[1], 0.0), h), min(max(out[2], 0.0), w), min(max(out[3], 0.0), h)]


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


def random_zoom_out(img, box, max_ratio=2.5):
    """Place the image on a larger mean-coloured canvas (independent width/height ratios)."""
    w, h = img.size
    nw, nh = int(w * random.uniform(1.0, max_ratio)), int(h * random.uniform(1.0, max_ratio))
    ox, oy = random.randint(0, nw - w), random.randint(0, nh - h)
    canvas = Image.new("RGB", (nw, nh), _FILL)
    canvas.paste(img, (ox, oy))
    if box is not None:
        box = [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]
    return canvas, box


def paste_on_background(img, box, background, min_frac=0.12, max_frac=0.6):
    """Cut the car out of `img` and paste it onto `background` at a random size and place."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    car = img.crop((x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)))
    bg_w, bg_h = background.size
    long_side = random.uniform(400, 800)
    s = long_side / max(bg_w, bg_h)
    bg = background.resize((max(1, round(bg_w * s)), max(1, round(bg_h * s))), Image.BILINEAR)
    bw, bh = bg.size
    cw, ch = car.size
    scale = random.uniform(min_frac, max_frac) * bw / cw
    scale = min(scale, 0.9 * bh / ch, 0.9 * bw / cw)
    cw, ch = max(8, round(cw * scale)), max(8, round(ch * scale))
    car = car.resize((cw, ch), Image.BILINEAR)
    px, py = random.randint(0, max(0, bw - cw)), random.randint(0, max(0, bh - ch))
    bg.paste(car, (px, py))
    return bg, [float(px), float(py), float(px + cw), float(py + ch)]


def occlude_with_patch(img, box, source, min_cover=0.15, max_cover=0.45):
    """Paste a piece of `source` (a no-car photo) over part of the car; the box stays the same."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return img
    area = random.uniform(min_cover, max_cover) * bw * bh
    aspect = random.uniform(0.4, 2.5)
    pw = int(min(bw, max(4, (area * aspect) ** 0.5)))
    ph = int(min(bh, max(4, (area / aspect) ** 0.5)))
    sw, sh = source.size
    cw, ch = min(sw, max(4, int(pw * random.uniform(0.5, 1.5)))), min(sh, max(4, int(ph * random.uniform(0.5, 1.5))))
    sx, sy = random.randint(0, sw - cw), random.randint(0, sh - ch)
    piece = source.crop((sx, sy, sx + cw, sy + ch)).resize((pw, ph), Image.BILINEAR)
    # place it fully inside the box
    px = int(x1 + random.uniform(0, bw - pw))
    py = int(y1 + random.uniform(0, bh - ph))
    img = img.copy()
    img.paste(piece, (px, py))
    return img


def degrade(img):
    """Blur and/or lower contrast, like a photo through rain, fog or a dirty window."""
    if random.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.02, 0.012 * max(img.size))))
    if random.random() < 0.6:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.4, 0.85))
    return img


def hflip(img, box):
    w = img.size[0]
    img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if box is not None:
        box = [w - box[2], box[1], w - box[0], box[3]]
    return img, box


class TrainAugment:
    def __init__(self, backgrounds: list[Path] | None = None, p_paste=0.25, p_crop=0.4, p_zoom_out=0.4,
                 p_flip=0.5, p_occlude=0.25, p_degrade=0.2):
        self.backgrounds = backgrounds or []
        self.p_paste, self.p_crop, self.p_zoom_out, self.p_flip = p_paste, p_crop, p_zoom_out, p_flip
        self.p_occlude, self.p_degrade = p_occlude, p_degrade
        self.color = T.Compose([T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomGrayscale(p=0.05)])

    def __call__(self, img, box):
        if box is not None and self.backgrounds and random.random() < self.p_paste:
            img, box = paste_on_background(img, box, load_rgb(random.choice(self.backgrounds)))
        elif random.random() < self.p_crop:
            img, box = random_crop_keep_box(img, box)
        elif random.random() < self.p_zoom_out:
            img, box = random_zoom_out(img, box)
        if random.random() < self.p_flip:
            img, box = hflip(img, box)
        if box is not None and self.backgrounds and random.random() < self.p_occlude:
            img = occlude_with_patch(img, box, load_rgb(random.choice(self.backgrounds)))
        if random.random() < self.p_degrade:
            img = degrade(img)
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
        resize: str = "letterbox",
        paste: bool = True,
        erase: bool = True,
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
        self.resize = resize
        self.augment = self.erase = None
        if train:
            backgrounds = [self.root / f for f in df.loc[df["has_car"] == 0, "filename"]] if paste else []
            self.augment = TrainAugment(backgrounds)
            if erase:
                self.erase = T.RandomErasing(p=0.3, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0)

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
            norm = torch.tensor(box_to_unit(box, w, h, self.img_size, self.resize), dtype=torch.float32)
            norm = norm.clamp(0.0, 1.0)
        else:
            norm = torch.zeros(4, dtype=torch.float32)
        x = preprocess(img, self.img_size, self.resize)
        if self.erase is not None:
            x = self.erase(x)
        return x, norm, torch.tensor(float(has_car))

    def image_size(self, idx: int) -> tuple[int, int]:
        with Image.open(self.root / self.df.iloc[idx]["filename"]) as im:
            return im.size
