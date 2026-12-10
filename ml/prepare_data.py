"""Phase 1: build labels.csv (with train / val / test splits) from Stanford Cars.

Works with both common copies of the dataset:

  * devkit version:  cars_train/, cars_test/, cars_train_annos.mat, cars_test_annos[_withlabels].mat
  * "by classes folder" Kaggle version: car_data/train/<model name>/00001.jpg,
    car_data/test/<model name>/00001.jpg, anno_train.csv, anno_test.csv
    (rows: filename, x1, y1, x2, y2, class; no header)

Every Stanford Cars image contains a car, so the "no car" examples the objectness head
needs come from one or both of:

  * --background-negatives N: N patches cut from the background of Stanford Cars images
    (areas that do not overlap the car's box), saved under <data-root>/background_negatives/
  * --neg-dir: a folder of images without cars (e.g. Caltech-101 without vehicle categories)

Output: one CSV with the columns

    filename,has_car,x1,y1,x2,y2,split

`filename` is relative to --data-root. Boxes are in pixels of the original image
(0-based, x2/y2 exclusive). Negatives have has_car = 0 and an empty box.

Splits (as in the project plan):
    train: 90% of the official training set + 80% of the negatives
    val:   10% of the official training set + 10% of the negatives
    test:  the official test set            + 10% of the negatives

Usage:
    python prepare_data.py --data-root "../Stanford Dataset" --background-negatives 1500 --visual-check 20
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BACKGROUND_DIR = "background_negatives"

# Caltech-101 categories that show cars or may contain them (random web images, street
# scenes). They are never used as negatives.
EXCLUDED_NEGATIVE_CATEGORIES = {"car_side", "background_google", "stop_sign"}

# Vehicles that are not cars: wheels, bodywork and roads, but no car. These are the hardest
# "no car" examples, so --n-hard-negatives adds extra images from them on top of the
# evenly spread --n-negatives.
HARD_NEGATIVE_CATEGORIES = {"motorbikes", "airplanes", "helicopter", "ferry", "ketch", "schooner", "wheelchair"}


# --------------------------------------------------------------------------- discovery
def _by_depth(paths):
    return sorted(paths, key=lambda p: (len(p.parts), str(p)))


def _find_file(root: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = [p for p in _by_depth(root.rglob(pattern)) if BACKGROUND_DIR not in p.parts]
        if matches:
            return matches[0]
    return None


def _contains_images(folder: Path) -> bool:
    return any(p.suffix.lower() in IMAGE_EXTS for p in folder.rglob("*"))


def _find_image_dir(root: Path, names: list[str]) -> Path | None:
    """First folder with one of `names` that contains images (directly or in subfolders)."""
    for name in names:
        for path in _by_depth(root.rglob(name)):
            if path.is_dir() and BACKGROUND_DIR not in path.parts and _contains_images(path):
                return path
    return None


def _find_negative_dir(root: Path) -> Path | None:
    for name in ("101_ObjectCategories", "caltech101", "caltech-101", "negatives"):
        for path in _by_depth(root.rglob(name)):
            if path.is_dir() and any(p.is_dir() for p in path.iterdir()):
                return path
    return None


def index_images(folder: Path) -> dict[str, Path]:
    """Map file name -> path for every image under `folder` (handles one subfolder per class)."""
    index: dict[str, Path] = {}
    for path in folder.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS and path.is_file():
            if path.name in index:
                raise SystemExit(f"two images are called {path.name} under {folder}: "
                                 f"{index[path.name]} and {path}")
            index[path.name] = path
    return index


# --------------------------------------------------------------------------- reading
def read_annotations(path: Path) -> list[dict]:
    """Return [{'fname', 'x1', 'y1', 'x2', 'y2'}] from a Stanford Cars .mat or .csv file.

    Stanford Cars boxes are 1-based and inclusive; they are converted to 0-based pixel
    edges (x1-1, y1-1, x2, y2) so that x2 - x1 is the box width.
    """
    raw = _read_csv_annotations(path) if path.suffix.lower() == ".csv" else _read_mat_annotations(path)
    return [{"fname": f, "x1": x1 - 1.0, "y1": y1 - 1.0, "x2": float(x2), "y2": float(y2)}
            for f, x1, y1, x2, y2 in raw]


def _read_mat_annotations(path: Path):
    from scipy.io import loadmat

    annos = np.atleast_1d(loadmat(str(path), squeeze_me=True)["annotations"])
    return [(str(a["fname"]), float(a["bbox_x1"]), float(a["bbox_y1"]), float(a["bbox_x2"]), float(a["bbox_y2"]))
            for a in annos]


def _read_csv_annotations(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line_no, rec in enumerate(csv.reader(f), 1):
            if not rec or not rec[0].strip():
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in rec[1:5])
            except (ValueError, IndexError):
                if line_no == 1:  # header row
                    continue
                raise SystemExit(f"{path}, line {line_no}: expected filename,x1,y1,x2,y2,class but got {rec}")
            rows.append((Path(rec[0].strip()).name, x1, y1, x2, y2))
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


# --------------------------------------------------------------------------- background patches
def background_patch(w: int, h: int, box, rng: random.Random, min_side: int = 64, max_aspect: float = 2.0,
                     margin: float = 0.02):
    """Pick a region of a w x h image that does not overlap `box`, or None if there is no room.

    Looks at the four strips around the box (left, right, above, below), keeps the part of
    each strip with an aspect ratio of at most `max_aspect`, and returns the largest one.
    """
    x1, y1, x2, y2 = box
    mx, my = margin * w, margin * h
    left, right = max(0.0, x1 - mx), min(float(w), x2 + mx)
    top, bottom = max(0.0, y1 - my), min(float(h), y2 + my)
    strips = [(0, 0, left, h), (right, 0, w, h), (0, 0, w, top), (0, bottom, w, h)]
    best = None
    for sx1, sy1, sx2, sy2 in strips:
        sw, sh = sx2 - sx1, sy2 - sy1
        pw, ph = min(sw, sh * max_aspect), min(sh, sw * max_aspect)
        if min(pw, ph) < min_side:
            continue
        if best is None or pw * ph > best[2] * best[3]:
            best = (sx1, sy1, pw, ph, sw, sh)
    if best is None:
        return None
    sx1, sy1, pw, ph, sw, sh = best
    px, py = sx1 + rng.uniform(0, sw - pw), sy1 + rng.uniform(0, sh - ph)
    return int(px), int(py), int(px + pw), int(py + ph)


def make_background_negatives(car_rows: list[dict], data_root: Path, n: int, rng: random.Random) -> list[Path]:
    """Cut up to n background patches from the given car images and save them as JPEGs."""
    out_dir = data_root / BACKGROUND_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for row in rng.sample(car_rows, len(car_rows)):
        if len(saved) >= n:
            break
        with Image.open(data_root / row["filename"]) as im:
            img = im.convert("RGB")
        box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
        region = background_patch(*img.size, box, rng)
        if region is None:
            continue
        name = Path(row["filename"]).stem
        split = row["split"]
        path = out_dir / split / f"{name}_bg.jpg"
        path.parent.mkdir(exist_ok=True)
        img.crop(region).save(path, quality=95)
        saved.append(path)
    return saved


# --------------------------------------------------------------------------- main logic
def build_rows(
    data_root: Path,
    train_dir: Path,
    test_dir: Path,
    train_annos: Path,
    test_annos: Path,
    neg_dir: Path | None = None,
    n_negatives: int = 1500,
    n_background: int = 0,
    val_fraction: float = 0.1,
    seed: int = 42,
    n_hard: int = 0,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    def rel(p: Path) -> str:
        return p.resolve().relative_to(data_root.resolve()).as_posix()

    missing = 0

    def add_split(annos: list[dict], images: dict[str, Path], split_of) -> None:
        nonlocal missing
        for i, a in enumerate(annos):
            path = images.get(a["fname"])
            if path is None:
                missing += 1
                continue
            rows.append(_pos_row(rel(path), a, split_of(i)))

    # Official training set -> 90% train / 10% val
    train = read_annotations(train_annos)
    order = list(range(len(train)))
    rng.shuffle(order)
    val_idx = set(order[: int(round(len(train) * val_fraction))])
    add_split(train, index_images(train_dir), lambda i: "val" if i in val_idx else "train")
    # Official test set -> test
    add_split(read_annotations(test_annos), index_images(test_dir), lambda i: "test")
    if missing:
        print(f"warning: {missing} annotated images were not found on disk and were skipped")

    # Negatives -> 80 / 10 / 10
    if n_background > 0:
        bg_dir = data_root / BACKGROUND_DIR
        if bg_dir.exists():
            shutil.rmtree(bg_dir)  # regenerate so the patches always match the current splits
        targets = {"train": round(n_background * 0.8), "val": round(n_background * 0.1)}
        targets["test"] = n_background - targets["train"] - targets["val"]
        for split, n in targets.items():
            cars = [r for r in rows if r["split"] == split]
            for path in make_background_negatives(cars, data_root, n, rng):
                rows.append(_neg_row(rel(path), split))
        n_made = sum(1 for r in rows if r["has_car"] == 0)
        print(f"cut {n_made} background patches into {bg_dir}")

    if neg_dir is not None and (n_negatives > 0 or n_hard > 0):
        by_cat = list_negative_images(neg_dir)
        negs = sample_negatives(by_cat, n_negatives, rng) if n_negatives > 0 else []
        if n_hard > 0:
            taken = set(negs)
            hard = {c: [p for p in paths if p not in taken] for c, paths in by_cat.items()
                    if c.lower() in HARD_NEGATIVE_CATEGORIES}
            extra = sample_negatives(hard, n_hard, rng)
            print(f"added {len(extra)} extra 'no car' images from vehicle categories: "
                  + ", ".join(sorted(hard)))
            negs += extra
            rng.shuffle(negs)  # spread the extra vehicles over train / val / test
        n_tr, n_va = int(round(len(negs) * 0.8)), int(round(len(negs) * 0.1))
        for j, path in enumerate(negs):
            rows.append(_neg_row(rel(path), "train" if j < n_tr else "val" if j < n_tr + n_va else "test"))
    return rows


def _pos_row(filename: str, a: dict, split: str) -> dict:
    return {"filename": filename, "has_car": 1, "x1": f"{a['x1']:.1f}", "y1": f"{a['y1']:.1f}",
            "x2": f"{a['x2']:.1f}", "y2": f"{a['y2']:.1f}", "split": split}


def _neg_row(filename: str, split: str) -> dict:
    return {"filename": filename, "has_car": 0, "x1": "", "y1": "", "x2": "", "y2": "", "split": split}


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
    """Draw the labelled boxes on n random car images (plus a few negatives) to check them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    with open(csv_path) as f:
        all_rows = list(csv.DictReader(f))
    rng = random.Random(seed)
    cars = [r for r in all_rows if r["has_car"] == "1"]
    negs = [r for r in all_rows if r["has_car"] == "0"]
    rows = rng.sample(cars, min(n, len(cars))) + rng.sample(negs, min(5, len(negs)))
    cols = 5
    nrows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 3.2, nrows * 2.6))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, r in zip(np.atleast_1d(axes).ravel(), rows):
        with Image.open(data_root / r["filename"]) as im:
            ax.imshow(im.convert("RGB"))
        if r["has_car"] == "1":
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", lw=2))
            ax.set_title(Path(r["filename"]).name, fontsize=8)
        else:
            ax.set_title("no car: " + Path(r["filename"]).name, fontsize=8, color="darkorange")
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
    p.add_argument("--train-annos", type=Path, help="cars_train_annos.mat or anno_train.csv (default: auto)")
    p.add_argument("--test-annos", type=Path, help="cars_test_annos_withlabels.mat or anno_test.csv (default: auto)")
    p.add_argument("--background-negatives", type=int, default=0, metavar="N",
                   help="cut N 'no car' patches from the background of Stanford Cars images")
    p.add_argument("--neg-dir", type=Path, help="optional folder of images without cars, e.g. 101_ObjectCategories")
    p.add_argument("--n-negatives", type=int, default=1500, help="how many images to take from --neg-dir")
    p.add_argument("--n-hard-negatives", type=int, default=0,
                   help="extra --neg-dir images from vehicle categories that are not cars (motorbikes, "
                        "airplanes, helicopters, boats, wheelchairs)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, help="output CSV (default: <data-root>/labels.csv)")
    p.add_argument("--visual-check", type=int, default=0, metavar="N", help="draw boxes on N random images")
    args = p.parse_args()

    root = args.data_root
    if not root.is_dir():
        raise SystemExit(f"data root not found: {root.resolve()}")
    train_annos = args.train_annos or _find_file(root, ["cars_train_annos.mat", "anno_train.csv"])
    test_annos = args.test_annos or _find_file(
        root, ["cars_test_annos_withlabels.mat", "cars_test_annos_withlabels*.mat", "cars_test_annos.mat",
               "anno_test.csv"])
    train_dir = args.train_dir or _find_image_dir(root, ["cars_train", "train"])
    test_dir = args.test_dir or _find_image_dir(root, ["cars_test", "test"])
    neg_dir = args.neg_dir or _find_negative_dir(root)

    print(f"train annotations: {train_annos}\ntest annotations:  {test_annos}")
    print(f"train images:      {train_dir}\ntest images:       {test_dir}")
    if neg_dir:
        print(f"negative images:   {neg_dir}")
    missing = [n for n, v in [("train annotations", train_annos), ("test annotations", test_annos),
                              ("train images", train_dir), ("test images", test_dir)] if v is None]
    if missing:
        raise SystemExit(f"could not find: {', '.join(missing)} under {root}. Pass the paths explicitly.")
    if neg_dir is None and args.background_negatives <= 0:
        print("warning: no 'no car' images. The objectness head will not learn to reject non-car images; "
              "add --background-negatives 1500")

    rows = build_rows(root, train_dir, test_dir, train_annos, test_annos, neg_dir,
                      args.n_negatives, args.background_negatives, args.val_fraction, args.seed,
                      n_hard=args.n_hard_negatives)
    out = args.out or root / "labels.csv"
    write_csv(rows, out)
    print(f"wrote {len(rows)} rows to {out}")
    print_summary(rows)

    if args.visual_check:
        visual_check(out, root, args.visual_check, here / "results" / "label_check.png", args.seed)


if __name__ == "__main__":
    main()
