"""Choose the objectness threshold ("is there a car?") and measure it on your own photos.

The threshold is chosen on the validation split only. Your own photos are a test set:
they are scored and shown, but never used to pick anything, so the numbers on them stay
an honest estimate of real-world behaviour.

    --cars DIR       real-world photos that contain a car (any folder layout)
    --no-cars DIR    real-world photos without a car

For each threshold it prints how many cars are found (recall) and how many no-car images
are rejected (specificity). The chosen threshold is the one that finds the most validation
cars while still rejecting at least --min-specificity of the validation no-car images
(the highest such threshold, to keep a margin against false alarms).

--compare-imagenet also scores every image with the original ImageNet MobileNetV2
classifier (the summed probability of its car classes; no training involved) and with
"both agree" (the geometric mean of both scores), and prints a table for each.

--write stores the chosen threshold of our own model in the checkpoint, so the backend
uses it automatically (a CONF_THRESHOLD environment variable still overrides it).

Usage:
    python tune_threshold.py --data-root "../Stanford_Dataset" --cars photos/car --no-cars photos/no_car
    python tune_threshold.py --data-root "../Stanford_Dataset" --cars photos/car --no-cars photos/no_car --compare-imagenet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from dataset import CarDetectionDataset, preprocess
from model import ImageNetCarScorer, build_model_from_checkpoint
from train import pick_device

IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".avif"}
OURS, IMAGENET, BOTH = "our model", "ImageNet classifier", "both agree"


@torch.no_grad()
def score_batch(x, model, imagenet) -> dict[str, torch.Tensor]:
    _, logits = model(x)
    scores = {OURS: torch.sigmoid(logits.float()).cpu()}
    if imagenet is not None:
        scores[IMAGENET] = imagenet(x).cpu()
        scores[BOTH] = torch.sqrt(scores[OURS] * scores[IMAGENET])
    return scores


def score_split(model, imagenet, ds, device, batch_size, workers):
    parts: dict[str, list] = {}
    labels = []
    for images, _, has_car in DataLoader(ds, batch_size=batch_size, num_workers=workers):
        for k, v in score_batch(images.to(device), model, imagenet).items():
            parts.setdefault(k, []).append(v)
        labels.append(has_car)
    return {k: torch.cat(v).numpy() for k, v in parts.items()}, torch.cat(labels).numpy()


def score_folder(model, imagenet, folder: Path, device, img_size, resize):
    if not folder.is_dir():
        raise SystemExit(f"folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    skipped = [p for p in files if p.suffix.lower() not in IMAGE_EXTS]
    parts: dict[str, list] = {}
    paths = []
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
        x = preprocess(img, img_size, resize).unsqueeze(0).to(device)
        for k, v in score_batch(x, model, imagenet).items():
            parts.setdefault(k, []).append(float(v[0]))
        paths.append(p)
    if skipped:
        print(f"{folder}: skipped {len(skipped)} file(s) that are not readable images: "
              + ", ".join(p.name for p in skipped[:10]) + (" ..." if len(skipped) > 10 else ""))
    if not paths:
        raise SystemExit(f"no images found in {folder}. Supported: {', '.join(sorted(IMAGE_EXTS))}. "
                         "Convert other formats (e.g. .heic) to .jpg first.")
    return {k: np.array(v) for k, v in parts.items()}, paths


def choose_threshold(car_groups, neg_groups, min_specificity, thresholds):
    """Return (threshold, rows); rows hold (t, recall, specificity) averaged over the groups given."""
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


def report(name, groups, car_keys, chosen, thresholds):
    print(f"\n=== {name} ===")
    header = f"{'threshold':>9} | " + " | ".join(f"{k:>12}" for k in groups)
    print(header)
    print("-" * len(header))
    for t in thresholds:
        cells = [f"{((v >= t) if k in car_keys else (v < t)).mean():>12.1%}" for k, v in groups.items()]
        mark = "  <- chosen on validation" if chosen is not None and t == chosen else ""
        print(f"{t:>9.2f} | " + " | ".join(cells) + mark)


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=here / "data")
    p.add_argument("--csv", type=Path)
    p.add_argument("--checkpoint", type=Path, default=here / "models" / "best.pt")
    p.add_argument("--cars", type=Path, help="folder of your own photos that contain a car (test only)")
    p.add_argument("--no-cars", type=Path, help="folder of your own photos without a car (test only)")
    p.add_argument("--min-specificity", type=float, default=0.95,
                   help="share of validation no-car images that must be rejected (default 0.95)")
    p.add_argument("--compare-imagenet", action="store_true",
                   help="also score with the ImageNet classifier and with 'both agree'")
    p.add_argument("--write", action="store_true", help="save our model's chosen threshold in the checkpoint")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    img_size, resize = cfg.get("img_size", 224), cfg.get("resize", "stretch")
    model = build_model_from_checkpoint(ckpt).to(device)
    imagenet = ImageNetCarScorer().to(device) if args.compare_imagenet else None

    ds = CarDetectionDataset(args.csv or args.data_root / "labels.csv", args.data_root, "val", img_size,
                             resize=resize)
    val_scores, val_labels = score_split(model, imagenet, ds, device, args.batch_size, args.workers)
    yours = {}
    for key, folder in (("your cars", args.cars), ("your no-car", args.no_cars)):
        if folder is not None:
            yours[key] = score_folder(model, imagenet, folder, device, img_size, resize)

    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    car_keys = {"val cars", "your cars"}
    print(f"checkpoint {args.checkpoint} (current threshold {cfg.get('threshold', 0.5)})")
    print(f"images: val cars {int((val_labels > 0.5).sum())}, val no-car {int((val_labels <= 0.5).sum())}"
          + "".join(f", {k} {len(paths)}" for k, (_, paths) in yours.items()))
    print("columns: car columns = share of cars found; no-car columns = share of no-car images rejected")

    chosen_by_scorer = {}
    for name in val_scores:
        v = val_scores[name]
        groups = {"val cars": v[val_labels > 0.5]}
        if "your cars" in yours:
            groups["your cars"] = yours["your cars"][0][name]
        groups["val no-car"] = v[val_labels <= 0.5]
        if "your no-car" in yours:
            groups["your no-car"] = yours["your no-car"][0][name]
        chosen, _ = choose_threshold([groups["val cars"]], [groups["val no-car"]], args.min_specificity, thresholds)
        chosen_by_scorer[name] = chosen
        report(name, groups, car_keys, chosen, thresholds)

    # summary: each scorer at its validation-chosen threshold, measured on your photos
    print("\n=== summary at the threshold chosen on validation ===")
    for name, chosen in chosen_by_scorer.items():
        if chosen is None:
            print(f"{name:>20}: no threshold rejects {args.min_specificity:.0%} of validation no-car images")
            continue
        parts = [f"threshold {chosen:.2f}"]
        for key, (scores, _) in yours.items():
            s = scores[name]
            rate = (s >= chosen).mean() if key in car_keys else (s < chosen).mean()
            parts.append(f"{key}: {rate:.1%} {'found' if key in car_keys else 'rejected'}")
        print(f"{name:>20}: " + " | ".join(parts))

    for key, (scores, paths) in yours.items():
        t = chosen_by_scorer[OURS] or 0.5
        wrong = [j for j, sc in enumerate(scores[OURS]) if (sc < t) == (key in car_keys)]
        if wrong:
            extra = " (ImageNet score in brackets)" if imagenet is not None else ""
            print(f"\n{key} that our model gets wrong at {t:.2f}{extra}:")
            for j in sorted(wrong, key=lambda j: scores[OURS][j]):
                im = f"  [{scores[IMAGENET][j]:.2f}]" if imagenet is not None else ""
                print(f"    p(car) = {scores[OURS][j]:.2f}{im}  {paths[j]}")

    chosen = chosen_by_scorer[OURS]
    if args.write:
        if chosen is None:
            raise SystemExit("nothing written: no threshold meets --min-specificity on validation")
        ckpt.setdefault("config", {})["threshold"] = float(chosen)
        torch.save(ckpt, args.checkpoint)
        print(f"\nsaved threshold {chosen:.2f} in {args.checkpoint}; restart the backend to use it")


if __name__ == "__main__":
    main()
