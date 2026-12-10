"""Choose the objectness threshold ("is there a car?") from data.

Scores the validation split (never the test split, which stays for reporting) and,
optionally, your own photos:

    --cars DIR       real-world photos that contain a car (any folder layout)
    --no-cars DIR    real-world photos without a car

and prints, for each threshold, how many cars are found (recall) and how many no-car
images are rejected (specificity). The recommended threshold is the one that finds the
most cars while still rejecting at least --min-specificity of the no-car images; among
equally good thresholds the highest is taken, to keep a margin against false alarms.

--write stores the chosen threshold in the checkpoint, so the backend uses it
automatically (a CONF_THRESHOLD environment variable still overrides it).

Usage:
    python tune_threshold.py --data-root "../Stanford_Dataset"
    python tune_threshold.py --data-root "../Stanford_Dataset" --cars my_photos/cars --no-cars my_photos/no_cars
    python tune_threshold.py --data-root "../Stanford_Dataset" --cars my_photos/cars --write
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from dataset import CarDetectionDataset, preprocess
from model import build_model_from_checkpoint
from train import pick_device

IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".avif"}


@torch.no_grad()
def score_split(model, ds, device, batch_size, workers) -> tuple[np.ndarray, np.ndarray]:
    probs, labels = [], []
    for images, _, has_car in DataLoader(ds, batch_size=batch_size, num_workers=workers):
        _, logits = model(images.to(device))
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(has_car)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def score_folder(model, folder: Path, device, img_size, resize) -> tuple[np.ndarray, list[Path]]:
    if not folder.is_dir():
        raise SystemExit(f"folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    skipped = [p for p in files if p.suffix.lower() not in IMAGE_EXTS]
    probs, paths = [], []
    for p in files:
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            with Image.open(p) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")  # same as the backend
        except Exception as exc:  # unreadable or unsupported file: report it and go on
            print(f"warning: cannot read {p}: {exc}")
            skipped.append(p)
            continue
        _, logit = model(preprocess(img, img_size, resize).unsqueeze(0).to(device))
        probs.append(float(torch.sigmoid(logit.float())[0]))
        paths.append(p)
    if skipped:
        print(f"{folder}: skipped {len(skipped)} file(s) that are not readable images: "
              + ", ".join(p.name for p in skipped[:10]) + (" ..." if len(skipped) > 10 else ""))
    return np.array(probs), paths


def choose_threshold(car_groups, neg_groups, min_specificity, thresholds):
    """Each group counts equally, so a handful of your own photos weighs as much as the val split."""
    def mean_rate(groups, fn):
        rates = [fn(g) for g in groups if len(g)]
        return float(np.mean(rates)) if rates else float("nan")

    rows = []
    for t in thresholds:
        recall = mean_rate(car_groups, lambda g: (g >= t).mean())
        spec = mean_rate(neg_groups, lambda g: (g < t).mean())
        rows.append((t, recall, spec))
    ok = [r for r in rows if not np.isnan(r[2]) and r[2] >= min_specificity]
    if not ok:
        return None, rows
    best_recall = max(r[1] for r in ok)
    return max(r[0] for r in ok if r[1] >= best_recall - 1e-9), rows


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=here / "data")
    p.add_argument("--csv", type=Path)
    p.add_argument("--checkpoint", type=Path, default=here / "models" / "best.pt")
    p.add_argument("--cars", type=Path, help="folder of your own photos that contain a car")
    p.add_argument("--no-cars", type=Path, help="folder of your own photos without a car")
    p.add_argument("--min-specificity", type=float, default=0.95,
                   help="share of no-car images that must still be rejected (default 0.95)")
    p.add_argument("--write", action="store_true", help="save the chosen threshold in the checkpoint")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    img_size, resize = cfg.get("img_size", 224), cfg.get("resize", "stretch")
    model = build_model_from_checkpoint(ckpt).to(device)

    ds = CarDetectionDataset(args.csv or args.data_root / "labels.csv", args.data_root, "val", img_size,
                             resize=resize)
    val_probs, val_labels = score_split(model, ds, device, args.batch_size, args.workers)
    car_groups = {"val cars": val_probs[val_labels > 0.5]}
    neg_groups = {"val no-car": val_probs[val_labels <= 0.5]}
    named = {}
    for key, folder, groups in (("your cars", args.cars, car_groups), ("your no-car", args.no_cars, neg_groups)):
        if folder is not None:
            probs, paths = score_folder(model, folder, device, img_size, resize)
            if len(probs) == 0:
                raise SystemExit(f"no images found in {folder}. Supported: {', '.join(sorted(IMAGE_EXTS))}. "
                                 "Convert other formats (e.g. .heic) to .jpg first.")
            groups[key] = probs
            named[key] = (probs, paths)

    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    chosen, rows = choose_threshold(list(car_groups.values()), list(neg_groups.values()),
                                    args.min_specificity, thresholds)

    groups = {**car_groups, **neg_groups}
    print(f"checkpoint {args.checkpoint} (current threshold {cfg.get('threshold', 0.5)})")
    print("images: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()) + "\n")
    header = f"{'threshold':>9} | " + " | ".join(f"{k:>12}" for k in groups) + " |   cars found   no-car rejected"
    print(header)
    print("-" * len(header))
    for t, recall, spec in rows:
        cells = []
        for k, v in groups.items():
            rate = (v >= t).mean() if k in car_groups else (v < t).mean()
            cells.append(f"{rate:>12.1%}")
        mark = "  <- chosen" if t == chosen else ""
        print(f"{t:>9.2f} | " + " | ".join(cells) + f" | {recall:>12.1%} {spec:>16.1%}{mark}")
    print("\n(car columns: share of cars found; no-car columns: share of no-car images rejected)")

    for key, (probs, paths) in named.items():
        wrong = [(pr, pa) for pr, pa in zip(probs, paths) if (pr < (chosen or 0.5)) == (key == "your cars")]
        if wrong:
            print(f"\n{key}: wrong at the chosen threshold:")
            for pr, pa in sorted(wrong, key=lambda x: x[0]):
                print(f"    p(car) = {pr:.2f}  {pa}")

    if chosen is None:
        print(f"\nNo threshold rejects at least {args.min_specificity:.0%} of the no-car images; "
              "lower --min-specificity.")
        return
    chosen_recall = next(r[1] for r in rows if r[0] == chosen)
    print(f"\nrecommended threshold: {chosen:.2f}  (cars found {chosen_recall:.1%})")
    if chosen_recall < 0.9:
        print("warning: fewer than 90% of the cars are found at this threshold; the model itself needs "
              "improving, a threshold cannot fix this")
    if args.write:
        ckpt.setdefault("config", {})["threshold"] = float(chosen)
        torch.save(ckpt, args.checkpoint)
        print(f"saved in {args.checkpoint}; restart the backend to use it")
    else:
        print("run again with --write to save it in the checkpoint")


if __name__ == "__main__":
    main()
