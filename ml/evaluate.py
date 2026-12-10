"""Phase 4: evaluate models/best.pt on the test split.

Localization (car images):        mean IoU, share of images with IoU >= 0.5 and >= 0.75
Car present or not (all images):  accuracy, precision, recall, F1, confusion matrix

Writes to results/:
    metrics.json, results.md, training_curves.png, confusion_matrix.png,
    test_predictions.png (predicted box vs true box), rejected_negatives.png,
    errors.png (misclassified images)

Usage:
    python evaluate.py --data-root data
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dataset import CarDetectionDataset, box_from_unit, load_rgb  # noqa: E402
from model import box_iou_pairwise, build_model_from_checkpoint, decode_boxes  # noqa: E402
from train import pick_device  # noqa: E402


@torch.no_grad()
def predict(model, loader, device):
    boxes, probs, gts, labels = [], [], [], []
    for images, gt, has_car in loader:
        pred_boxes, obj_logits = model(images.to(device))
        boxes.append(decode_boxes(pred_boxes.float()).cpu())
        probs.append(torch.sigmoid(obj_logits.float()).cpu())
        gts.append(gt)
        labels.append(has_car)
    return torch.cat(boxes), torch.cat(probs), torch.cat(gts), torch.cat(labels)


def compute_metrics(boxes, probs, gts, labels, threshold=0.5) -> dict:
    pos = labels > 0.5
    iou = box_iou_pairwise(boxes[pos], gts[pos]) if pos.any() else torch.zeros(0)
    pred = probs >= threshold
    truth = labels > 0.5
    tp = int((pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n_neg = tn + fp
    return {
        "threshold": threshold,
        "n_images": int(len(labels)),
        "n_car_images": int(truth.sum()),
        "n_no_car_images": int((~truth).sum()),
        "localization": {
            "mean_iou": float(iou.mean()) if len(iou) else 0.0,
            "median_iou": float(iou.median()) if len(iou) else 0.0,
            "acc_iou_0.5": float((iou >= 0.5).float().mean()) if len(iou) else 0.0,
            "acc_iou_0.75": float((iou >= 0.75).float().mean()) if len(iou) else 0.0,
        },
        "classification": {
            "accuracy": (tp + tn) / max(len(labels), 1),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": tn / n_neg if n_neg else 0.0,
            "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        },
    }


# --------------------------------------------------------------------------- plots
def plot_training_curves(history_path: Path, out: Path) -> bool:
    if not history_path.exists():
        return False
    h = json.loads(history_path.read_text())
    ep = [r["epoch"] for r in h]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ["loss", "miou", "obj_acc"], ["Loss", "Mean IoU", "Objectness accuracy"]):
        ax.plot(ep, [r[f"train_{key}"] for r in h], label="train", color="#2a6fdb")
        ax.plot(ep, [r[f"val_{key}"] for r in h], label="validation", color="#e8590c")
        stage2 = [r["epoch"] for r in h if r["stage"] == "stage2"]
        if stage2:
            ax.axvline(stage2[0] - 0.5, color="gray", ls="--", lw=1)
            ax.text(stage2[0] - 0.3, ax.get_ylim()[1], "fine-tuning", va="top", fontsize=8, color="gray")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def plot_confusion(cm: dict, out: Path) -> None:
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], ["no car", "car"])
    ax.set_yticks([0, 1], ["no car", "car"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13)
    ax.set_title("Car present: confusion matrix")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_grid(items, data_root: Path, out: Path, title: str, cols: int = 4, img_size: int = 224,
              resize: str = "letterbox") -> None:
    """items: list of dicts with filename, prob, and optional pred/gt boxes (0-1 model input) and iou."""
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.9))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, it in zip(axes, items):
        img = load_rgb(data_root / it["filename"])
        w, h = img.size
        ax.imshow(img)
        for key, color in (("gt", "lime"), ("pred", "red")):
            b = it.get(key)
            if b is not None:
                x1, y1, x2, y2 = box_from_unit(b, w, h, img_size, resize)
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, lw=2))
        label = f"p(car)={it['prob']:.2f}"
        if it.get("iou") is not None:
            label += f"  IoU={it['iou']:.2f}"
        ax.set_title(label, fontsize=9)
    fig.suptitle(title + "   (green = true box, red = predicted box)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def write_markdown(m: dict, out: Path) -> None:
    loc, cls = m["localization"], m["classification"]
    cm = cls["confusion_matrix"]
    text = f"""# Test results

Test set: {m['n_images']} images ({m['n_car_images']} with a car, {m['n_no_car_images']} without).
Objectness threshold: {m['threshold']}.

## Localization (car images)

| Metric | Value |
|---|---|
| Mean IoU | {loc['mean_iou']:.4f} |
| Median IoU | {loc['median_iou']:.4f} |
| Detection accuracy (IoU >= 0.5) | {loc['acc_iou_0.5']:.2%} |
| Detection accuracy (IoU >= 0.75) | {loc['acc_iou_0.75']:.2%} |

## Car present or not (all test images)

| Metric | Value |
|---|---|
| Accuracy | {cls['accuracy']:.2%} |
| Precision | {cls['precision']:.4f} |
| Recall | {cls['recall']:.4f} |
| F1 | {cls['f1']:.4f} |
| Specificity (no-car images rejected) | {cls['specificity']:.2%} |

Confusion matrix (rows = actual, columns = predicted):

| | predicted no car | predicted car |
|---|---|---|
| **actual no car** | {cm['tn']} | {cm['fp']} |
| **actual car** | {cm['fn']} | {cm['tp']} |
"""
    out.write_text(text)


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=here / "data")
    p.add_argument("--csv", type=Path)
    p.add_argument("--checkpoint", type=Path, default=here / "models" / "best.pt")
    p.add_argument("--history", type=Path, help="history.json (default: next to the checkpoint)")
    p.add_argument("--out-dir", type=Path, default=here / "results")
    p.add_argument("--split", default="test")
    p.add_argument("--threshold", type=float, help="objectness threshold (default: from checkpoint)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)
    p.add_argument("--n-samples", type=int, default=16, help="images per example grid")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(ckpt).to(device)
    cfg = ckpt.get("config", {})
    threshold = args.threshold if args.threshold is not None else cfg.get("threshold", 0.5)
    csv_path = args.csv or args.data_root / "labels.csv"

    img_size, resize = cfg.get("img_size", 224), cfg.get("resize", "stretch")
    ds = CarDetectionDataset(csv_path, args.data_root, args.split, img_size, limit=args.limit, resize=resize)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, shuffle=False)
    print(f"evaluating {args.checkpoint} (epoch {ckpt.get('epoch')}) on {len(ds)} {args.split} images ({device})")
    boxes, probs, gts, labels = predict(model, loader, device)

    m = compute_metrics(boxes, probs, gts, labels, threshold)
    m["checkpoint"] = str(args.checkpoint)
    m["checkpoint_epoch"] = ckpt.get("epoch")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    write_markdown(m, args.out_dir / "results.md")
    print((args.out_dir / "results.md").read_text())

    # ---- plots
    history = args.history or args.checkpoint.parent / "history.json"
    if plot_training_curves(history, args.out_dir / "training_curves.png"):
        print("saved training_curves.png")
    plot_confusion(m["classification"]["confusion_matrix"], args.out_dir / "confusion_matrix.png")

    rng = random.Random(args.seed)
    fnames = ds.df["filename"].tolist()
    pos_idx = [i for i in range(len(ds)) if labels[i] > 0.5]
    neg_idx = [i for i in range(len(ds)) if labels[i] <= 0.5]
    ious = {}
    if pos_idx:
        iou_t = box_iou_pairwise(boxes[pos_idx], gts[pos_idx])
        ious = {i: float(v) for i, v in zip(pos_idx, iou_t)}

    def item(i, show_pred=True):
        car = labels[i] > 0.5
        return {"filename": fnames[i], "prob": float(probs[i]),
                "gt": gts[i].tolist() if car else None,
                "pred": boxes[i].tolist() if show_pred and probs[i] >= threshold else None,
                "iou": ious.get(i)}

    k = args.n_samples
    plot_grid([item(i) for i in rng.sample(pos_idx, min(k, len(pos_idx)))], args.data_root,
              args.out_dir / "test_predictions.png", "Random test images with a car", img_size=img_size, resize=resize)
    rejected = [i for i in neg_idx if probs[i] < threshold]
    plot_grid([item(i) for i in rng.sample(rejected, min(k, len(rejected)))], args.data_root,
              args.out_dir / "rejected_negatives.png", "Correctly rejected non-car images", img_size=img_size,
              resize=resize)
    errors = [i for i in range(len(ds)) if (probs[i] >= threshold) != (labels[i] > 0.5)]
    worst_loc = sorted(pos_idx, key=lambda i: ious.get(i, 1.0))[: k // 2]
    plot_grid([item(i) for i in (rng.sample(errors, min(k // 2, len(errors))) + worst_loc)], args.data_root,
              args.out_dir / "errors.png", "Misclassified images and worst boxes", img_size=img_size, resize=resize)
    print(f"plots written to {args.out_dir}")


if __name__ == "__main__":
    main()
