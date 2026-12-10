"""Create a tiny fake dataset with the same layout as Stanford Cars + Caltech-101.

Used by the tests to run the whole pipeline (prepare -> train -> evaluate -> API)
without downloading anything. "Cars" are coloured rectangles with two wheels;
negatives are noise and circles.

    python tests/make_fake_dataset.py OUT_DIR [--n-train 60 --n-test 30 --n-neg 40]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import savemat


def _car_image(rng: random.Random, grayscale: bool = False):
    w, h = rng.randint(160, 320), rng.randint(120, 240)
    img = Image.new("RGB", (w, h), tuple(rng.randint(120, 255) for _ in range(3)))
    d = ImageDraw.Draw(img)
    bw, bh = int(w * rng.uniform(0.4, 0.8)), int(h * rng.uniform(0.3, 0.6))
    x1, y1 = rng.randint(0, w - bw), rng.randint(0, h - bh)
    x2, y2 = x1 + bw, y1 + bh
    d.rectangle([x1, y1 + bh // 3, x2 - 1, y2 - bh // 5], fill=(200, 20, 20))
    d.rectangle([x1 + bw // 4, y1, x2 - bw // 4, y1 + bh // 3], fill=(150, 10, 10))
    r = bh // 5
    for cx in (x1 + bw // 4, x2 - bw // 4):
        d.ellipse([cx - r, y2 - 2 * r, cx + r, y2 - 1], fill=(10, 10, 10))
    if grayscale:
        img = img.convert("L")
    # .mat boxes are 1-based and inclusive
    return img, (x1 + 1, y1 + 1, x2, y2)


def _neg_image(rng: random.Random):
    w, h = rng.randint(160, 320), rng.randint(120, 240)
    arr = np.random.default_rng(rng.randint(0, 10**6)).integers(0, 255, (h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    for _ in range(3):
        cx, cy, r = rng.randint(0, w), rng.randint(0, h), rng.randint(10, 50)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(rng.randint(0, 255) for _ in range(3)))
    return img


def _write_split(folder: Path, mat_path: Path, n: int, rng: random.Random, layout: str = "devkit") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(1, n + 1):
        img, (x1, y1, x2, y2) = _car_image(rng, grayscale=(i % 10 == 0))
        fname = f"{i:05d}.jpg"
        cls = 1 + i % 3
        # "by classes folder" layout: one subfolder per car model
        target = folder / f"Model {cls} 2012" if layout == "classes" else folder
        target.mkdir(exist_ok=True)
        img.save(target / fname, quality=92)
        records.append((x1, y1, x2, y2, cls, fname))
    if layout == "classes":
        mat_path.parent.mkdir(parents=True, exist_ok=True)
        with open(mat_path, "w", newline="") as f:  # no header, like the Kaggle files
            for x1, y1, x2, y2, cls, fname in records:
                f.write(f"{fname},{x1},{y1},{x2},{y2},{cls}\n")
        return
    dtype = [("bbox_x1", "O"), ("bbox_y1", "O"), ("bbox_x2", "O"), ("bbox_y2", "O"), ("class", "O"), ("fname", "O")]
    annos = np.array([tuple(np.array([[v]]) if not isinstance(v, str) else np.array([v]) for v in r)
                      for r in records], dtype=dtype).reshape(1, -1)
    mat_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(mat_path), {"annotations": annos})


def make_classes_layout(out: Path, n_train=60, n_test=30, seed=0) -> Path:
    """Kaggle "Stanford Car Dataset by classes folder": anno_*.csv + car_data/car_data/{train,test}/<model>/."""
    rng = random.Random(seed)
    _write_split(out / "car_data" / "car_data" / "train", out / "anno_train.csv", n_train, rng, "classes")
    _write_split(out / "car_data" / "car_data" / "test", out / "anno_test.csv", n_test, rng, "classes")
    (out / "names.csv").write_text("Model 1 2012\nModel 2 2012\nModel 3 2012\n")
    return out


def make(out: Path, n_train=60, n_test=30, n_neg=40, seed=0) -> Path:
    rng = random.Random(seed)
    _write_split(out / "stanford_cars" / "cars_train", out / "stanford_cars" / "devkit" / "cars_train_annos.mat",
                 n_train, rng)
    _write_split(out / "stanford_cars" / "cars_test",
                 out / "stanford_cars" / "devkit" / "cars_test_annos_withlabels.mat", n_test, rng)
    neg_root = out / "caltech101" / "101_ObjectCategories"
    for cat in ("noise", "circles", "car_side", "Motorbikes"):  # car_side must be excluded by prepare_data
        (neg_root / cat).mkdir(parents=True, exist_ok=True)
    for i in range(12):  # a vehicle category that is a valid (hard) negative
        _neg_image(rng).save(neg_root / "Motorbikes" / f"image_{i:04d}.jpg")
    for i in range(n_neg):
        _neg_image(rng).save(neg_root / ("noise" if i % 2 else "circles") / f"image_{i:04d}.jpg")
    _car_image(rng)[0].save(neg_root / "car_side" / "image_0001.jpg")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--n-train", type=int, default=60)
    p.add_argument("--n-test", type=int, default=30)
    p.add_argument("--n-neg", type=int, default=40)
    a = p.parse_args()
    make(a.out, a.n_train, a.n_test, a.n_neg)
    print(f"fake dataset written to {a.out}")
