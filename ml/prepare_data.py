"""Phase 1: build labels.csv (with train / val / test splits) from Stanford Cars + negatives.

Reads the bounding boxes from the Stanford Cars devkit .mat files, samples about 1,500
non-car images (e.g. Caltech-101 without vehicle categories) and writes one CSV:

    filename,has_car,x1,y1,x2,y2,split

`filename` is relative to --data-root. Boxes are in pixels of the original image
(0-based, x2/y2 exclusive). Negatives have has_car = 0 and an empty box.

Splits (as in the project plan):
    train: 90% of the official training set + 80% of the negatives
    val:   10% of the official training set + 10% of the negatives
    test:  the official test set            + 10% of the negatives

Usage:
    python prepare_data.py --data-root data            # auto-discovers files under data/
    python prepare_data.py --data-root data --visual-check 20
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Caltech-101 categories that contain cars or other vehicles (or random web images
# that may contain cars). They are never used as negatives.
EXCLUDED_NEGATIVE_CATEGORIES = {
    "car_side",
    "motorbikes",
    "airplanes",
    "ferry",
    "helicopter",
    "ketch",
    "schooner",
    "wheelchair",
    "background_google",
}


# --------------------------------------------------------------------------- discovery
def _find_file(root: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(root.rglob(pattern), key=lambda p: (len(p.parts), str(p)))
        if matches:
            return matches[0]
    return None


def _find_image_dir(root: Path, dir_name: str, probe: str) -> Path | None:
    """Find the folder called `dir_name` that directly contains the image `probe`."""
    candidates = sorted(root.rglob(probe), key=lambda p: (len(p.parts), str(p)))
    for path in candidates:
        if path.parent.name == dir_name:
            return path.parent
    return None


def _find_negative_dir(root: Path) -> Path | None:
    for name in ("101_ObjectCategories", "caltech101", "caltech-101", "negatives"):
        for path in sorted(root.rglob(name), key=lambda p: len(p.parts)):
            if path.is_dir() and any(p.is_dir() for p in path.iterdir()):
                return path
    return None


# --------------------------------------------------------------------------- reading
def read_annotations(mat_path: Path) -> list[dict]:
    """Return [{'fname', 'x1', 'y1', 'x2', 'y2'}] from a Stanford Cars .mat file.

    The .mat boxes are 1-based and inclusive; they are converted to 0-based pixel
    edges (x1-1, y1-1, x2, y2) so that x2 - x1 is the box width.
    """
    annos = loadmat(str(mat_path), squeeze_me=True)["annotations"]
    annos = np.atleast_1d(annos)
    rows = []
    for a in annos:
        rows.append(
            {
                "fname": str(a["fname"]),
                "x1": float(a["bbox_x1"]) - 1.0,
                "y1": float(a["bbox_y1"]) - 1.0,
                "x2": float(a["bbox_x2"]),
                "y2": float(a["bbox_y2"]),
            }
        )
    return rows


def list_negative_images(neg_dir: Path) -> dict[str, list[Path]]:
    """Group negative images by category folder, skipping vehicle categories."""
    by_cat: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(neg_dir.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
            continue
        cat = path.parent.name if path.parent != neg_dir else "_root"
        if cat.lower() in EXCLUDED_NEGATIVE_CATEGORIES:
            continue
        by_cat[cat].append(path)
    return by_cat


def sample_negatives(by_cat: dict[str, list[Path]], n: int, rng: random.Random) -> list[Path]:
    """Round-robin over categories so the negatives are spread across many classes."""
    pools = {c: rng.sample(paths, len(paths)) for c, paths in by_cat.items()}
    cats = sorted(pools)
    chosen: list[Path] = []
    while len(chosen) < n and any(pools.values()):
        rng.shuffle(cats)
        for c in cats:
            if pools[c] and len(chosen) < n:
                chosen.append(pools[c].pop())
    return chosen


# --------------------------------------------------------------------------- main logic
def build_rows(
    data_root: Path,
    train_dir: Path,
    test_dir: Path,
    train_annos: Path,
    test_annos: Path,
    neg_dir: Path | None,
    n_negatives: int,
    val_fraction: float,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    def rel(p: Path) -> str:
        return p.resolve().relative_to(data_root.resolve()).as_posix()

    # Official training set -> 90% train / 10% val
    train = read_annotations(train_annos)
    order = list(range(len(train)))
    rng.shuffle(order)
    n_val = int(round(len(train) * val_fraction))
    val_idx = set(order[:n_val])
    missing = 0
    for i, a in enumerate(train):
        path = train_dir / a["fname"]
        if not path.exists():
            missing += 1
            continue
        rows.append(_pos_row(rel(path), a, "val" if i in val_idx else "train"))

    # Official test set -> test
    for a in read_annotations(test_annos):
        path = test_dir / a["fname"]
        if not path.exists():
            missing += 1
            continue
        rows.append(_pos_row(rel(path), a, "test"))
    if missing:
        print(f"warning: {missing} annotated images were not found on disk and were skipped")

    # Negatives -> 80 / 10 / 10
    if neg_dir is not None and n_negatives > 0:
        negs = sample_negatives(list_negative_images(neg_dir), n_negatives, rng)
        n_neg_train = int(round(len(negs) * 0.8))
        n_neg_val = int(round(len(negs) * 0.1))
        for j, path in enumerate(negs):
            split = "train" if j < n_neg_train else "val" if j < n_neg_train + n_neg_val else "test"
            rows.append(
                {"filename": rel(path), "has_car": 0, "x1": "", "y1": "", "x2": "", "y2": "", "split": split}
            )
    return rows


def _pos_row(filename: str, a: dict, split: str) -> dict:
    return {
        "filename": filename,
        "has_car": 1,
        "x1": f"{a['x1']:.1f}",
        "y1": f"{a['y1']:.1f}",
        "x2": f"{a['x2']:.1f}",
        "y2": f"{a['y2']:.1f}",
        "split": split,
    }


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "has_car", "x1", "y1", "x2", "y2", "split"])
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    counts: dict[tuple[str, int], int] = defaultdict(int)
    for r in rows:
        counts[(r["split"], int(r["has_car"]))] += 1
    print(f"{'split':<7}{'cars':>8}{'no car':>9}{'total':>8}")
    for split in ("train", "val", "test"):
        pos, neg = counts[(split, 1)], counts[(split, 0)]
        print(f"{split:<7}{pos:>8}{neg:>9}{pos + neg:>8}")


def visual_check(csv_path: Path, data_root: Path, n: int, out_path: Path, seed: int = 0) -> None:
    """Draw the labelled boxes on n random car images so you can confirm they line up."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from PIL import Image

    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r["has_car"] == "1"]
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    cols = 5
    nrows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 3.2, nrows * 2.6))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, r in zip(np.atleast_1d(axes).ravel(), rows):
        img = Image.open(data_root / r["filename"]).convert("RGB")
        ax.imshow(img)
        x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", lw=2))
        ax.set_title(Path(r["filename"]).name, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"visual check written to {out_path}")


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=here / "data")
    p.add_argument("--train-dir", type=Path, help="folder with the official training images (default: auto)")
    p.add_argument("--test-dir", type=Path, help="folder with the official test images (default: auto)")
    p.add_argument("--train-annos", type=Path, help="cars_train_annos.mat (default: auto)")
    p.add_argument("--test-annos", type=Path, help="cars_test_annos_withlabels.mat (default: auto)")
    p.add_argument("--neg-dir", type=Path, help="folder of negative images, e.g. 101_ObjectCategories")
    p.add_argument("--n-negatives", type=int, default=1500)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, help="output CSV (default: <data-root>/labels.csv)")
    p.add_argument("--visual-check", type=int, default=0, metavar="N", help="draw boxes on N random images")
    args = p.parse_args()

    root = args.data_root
    train_annos = args.train_annos or _find_file(root, ["cars_train_annos.mat"])
    test_annos = args.test_annos or _find_file(
        root, ["cars_test_annos_withlabels.mat", "cars_test_annos_withlabels*.mat", "cars_test_annos.mat"]
    )
    train_dir = args.train_dir or _find_image_dir(root, "cars_train", "00001.jpg")
    test_dir = args.test_dir or _find_image_dir(root, "cars_test", "00001.jpg")
    neg_dir = args.neg_dir or _find_negative_dir(root)

    print(f"train annotations: {train_annos}\ntest annotations:  {test_annos}")
    print(f"train images:      {train_dir}\ntest images:       {test_dir}\nnegatives:         {neg_dir}")
    missing = [n for n, v in [("train annotations", train_annos), ("test annotations", test_annos),
                              ("train images", train_dir), ("test images", test_dir)] if v is None]
    if missing:
        raise SystemExit(f"could not find: {', '.join(missing)} under {root}. Pass the paths explicitly.")
    if neg_dir is None:
        print("warning: no negative images found; the objectness head will not learn to reject non-cars")

    rows = build_rows(root, train_dir, test_dir, train_annos, test_annos, neg_dir,
                      args.n_negatives, args.val_fraction, args.seed)
    out = args.out or root / "labels.csv"
    write_csv(rows, out)
    print(f"wrote {len(rows)} rows to {out}")
    print_summary(rows)

    if args.visual_check:
        visual_check(out, root, args.visual_check, here / "results" / "label_check.png", args.seed)


if __name__ == "__main__":
    main()
