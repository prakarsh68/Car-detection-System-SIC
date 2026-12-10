"""Phase 3: two-stage training.

Stage 1 (head training): backbone frozen, train the custom heads (Adam, lr 1e-3).
Stage 2 (fine-tuning):   unfreeze the last backbone blocks, lower lr (1e-4).

The checkpoint with the best validation mean IoU is saved to models/best.pt.
Loss, IoU and objectness accuracy are logged every epoch to models/history.json
(and models/history.csv).

Usage:
    python train.py --data-root data
    python train.py --data-root data --epochs1 10 --epochs2 15 --batch-size 64
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import IMAGENET_MEAN, IMAGENET_STD, CarDetectionDataset
from model import CarDetector, box_iou_pairwise, decode_boxes, detection_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, device, neg_weight, lambda_box, optimizer=None, scaler=None, scheduler=None,
              threshold=0.5, log_every=0):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "obj": 0.0, "l1": 0.0, "giou": 0.0}
    n_seen = n_correct = 0
    ious: list[torch.Tensor] = []
    use_amp = scaler is not None

    for step, (images, boxes, has_car) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        boxes = boxes.to(device, non_blocking=True)
        has_car = has_car.to(device, non_blocking=True)

        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=use_amp):
            pred_boxes, obj_logits = model(images)
            losses = detection_loss(pred_boxes, obj_logits.float(), boxes, has_car, neg_weight, lambda_box)

        if training:
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(losses["loss"]).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["loss"].backward()
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

        bs = images.size(0)
        for k in totals:
            totals[k] += float(losses[k].detach()) * bs
        n_seen += bs
        pred_car = torch.sigmoid(obj_logits.float()) >= threshold
        n_correct += int((pred_car == (has_car > 0.5)).sum())
        pos = has_car > 0.5
        if pos.any():
            ious.append(box_iou_pairwise(decode_boxes(pred_boxes[pos].float().detach()), boxes[pos]).cpu())

        if log_every and step % log_every == 0:
            print(f"    step {step}/{len(loader)}  loss {totals['loss'] / n_seen:.4f}", flush=True)

    iou = torch.cat(ious) if ious else torch.zeros(0)
    out = {k: v / max(n_seen, 1) for k, v in totals.items()}
    out["miou"] = float(iou.mean()) if len(iou) else 0.0
    out["acc50"] = float((iou >= 0.5).float().mean()) if len(iou) else 0.0
    out["obj_acc"] = n_correct / max(n_seen, 1)
    return out


def make_optimizer(model, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def cosine_with_warmup(optimizer, total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=here / "data")
    p.add_argument("--csv", type=Path, help="labels CSV (default: <data-root>/labels.csv)")
    p.add_argument("--out-dir", type=Path, default=here / "models")
    p.add_argument("--epochs1", type=int, default=10, help="stage 1 epochs (frozen backbone)")
    p.add_argument("--epochs2", type=int, default=15, help="stage 2 epochs (fine-tuning)")
    p.add_argument("--lr1", type=float, default=1e-3)
    p.add_argument("--lr2", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--unfreeze-blocks", type=int, default=6,
                   help="number of MobileNetV2 blocks (of 19) to fine-tune in stage 2")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--resize", choices=["letterbox", "stretch"], default="letterbox",
                   help="letterbox keeps the aspect ratio and pads; stretch squashes to a square")
    p.add_argument("--no-paste", action="store_true", help="disable pasting cars onto background patches")
    p.add_argument("--no-erase", action="store_true", help="disable random erasing")
    p.add_argument("--lambda-box", type=float, default=2.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    p.add_argument("--no-pretrained", action="store_true", help="random init (for tests only)")
    p.add_argument("--limit", type=int, help="use at most N images per split (quick experiments)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=0, help="print running loss every N steps")
    args = p.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    csv_path = args.csv or args.data_root / "labels.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CarDetectionDataset(csv_path, args.data_root, "train", args.img_size, train=True, limit=args.limit,
                                   resize=args.resize, paste=not args.no_paste, erase=not args.no_erase)
    val_ds = CarDetectionDataset(csv_path, args.data_root, "val", args.img_size, train=False, limit=args.limit,
                                 resize=args.resize)
    n_pos = int(train_ds.has_car.sum())
    n_neg = len(train_ds) - n_pos
    neg_weight = n_pos / n_neg if n_neg else 1.0
    print(f"device: {device} | train {len(train_ds)} ({n_pos} cars, {n_neg} no car) | val {len(val_ds)} "
          f"| negative weight {neg_weight:.2f}")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > args.batch_size, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = CarDetector(pretrained=not args.no_pretrained, hidden=args.hidden, dropout=args.dropout).to(device)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and not args.no_amp else None

    config = {
        "arch": "mobilenet_v2",
        "img_size": args.img_size,
        "resize": args.resize,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "threshold": 0.5,
    }
    history: list[dict] = []
    best_miou = -1.0
    stages = [
        ("stage1", 0, args.epochs1, args.lr1),
        ("stage2", args.unfreeze_blocks, args.epochs2, args.lr2),
    ]
    epoch_global = 0
    for stage, n_blocks, epochs, lr in stages:
        if epochs <= 0:
            continue
        model.set_trainable_blocks(n_blocks)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n=== {stage}: {epochs} epochs, lr {lr}, trainable backbone blocks {n_blocks}, "
              f"trainable params {n_params:,}")
        optimizer = make_optimizer(model, lr, args.weight_decay)
        steps = epochs * len(train_loader)
        scheduler = cosine_with_warmup(optimizer, steps, warmup_steps=min(len(train_loader), steps // 10))

        for epoch in range(1, epochs + 1):
            epoch_global += 1
            t0 = time.time()
            tr = run_epoch(model, train_loader, device, neg_weight, args.lambda_box, optimizer, scaler, scheduler,
                           log_every=args.log_every)
            va = run_epoch(model, val_loader, device, neg_weight, args.lambda_box)
            row = {"epoch": epoch_global, "stage": stage, "lr": optimizer.param_groups[0]["lr"],
                   **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()},
                   "seconds": time.time() - t0}
            history.append(row)
            improved = va["miou"] > best_miou
            if improved:
                best_miou = va["miou"]
                torch.save({"model": model.state_dict(), "config": config, "epoch": epoch_global,
                            "stage": stage, "val": va}, args.out_dir / "best.pt")
            print(f"[{stage} {epoch:>2}/{epochs}] train loss {tr['loss']:.4f} mIoU {tr['miou']:.3f} "
                  f"obj acc {tr['obj_acc']:.3f} | val loss {va['loss']:.4f} mIoU {va['miou']:.3f} "
                  f"IoU>=.5 {va['acc50']:.3f} obj acc {va['obj_acc']:.3f} | {row['seconds']:.0f}s"
                  f"{'  * saved' if improved else ''}", flush=True)
            _save_history(history, args.out_dir)

    torch.save({"model": model.state_dict(), "config": config, "epoch": epoch_global}, args.out_dir / "last.pt")
    print(f"\nbest validation mean IoU {best_miou:.4f} -> {args.out_dir / 'best.pt'}")


def _save_history(history: list[dict], out_dir: Path) -> None:
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
