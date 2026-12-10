"""End-to-end tests on a tiny fake dataset: prepare -> dataset -> train -> evaluate."""

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CarDetectionDataset, hflip, random_crop_keep_box, random_zoom_out  # noqa: E402
from make_fake_dataset import make  # noqa: E402
from model import CarDetector, box_iou_pairwise, decode_boxes, detection_loss  # noqa: E402
from PIL import Image  # noqa: E402


def run(*args, cwd=ML):
    out = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = make(tmp_path_factory.mktemp("data"), n_train=40, n_test=20, n_neg=20)
    run("prepare_data.py", "--data-root", root)
    return root


def test_prepare_data_splits(data):
    rows = list(csv.DictReader(open(data / "labels.csv")))
    by = {(r["split"], r["has_car"]) for r in rows}
    assert {("train", "1"), ("val", "1"), ("test", "1"), ("train", "0"), ("val", "0"), ("test", "0")} <= by
    assert sum(r["split"] == "test" and r["has_car"] == "1" for r in rows) == 20
    assert sum(r["split"] in ("train", "val") and r["has_car"] == "1" for r in rows) == 40
    assert not any("car_side" in r["filename"] for r in rows), "vehicle categories must be excluded"
    neg = [r for r in rows if r["has_car"] == "0"]
    assert all(r["x1"] == "" for r in neg)
    # .mat boxes are 1-based inclusive -> 0-based edges
    first = next(r for r in rows if r["filename"].endswith("cars_train/00001.jpg"))
    assert float(first["x1"]) >= 0


def test_dataset_outputs(data):
    ds = CarDetectionDataset(data / "labels.csv", data, "train", train=True)
    for i in range(len(ds)):
        x, box, has_car = ds[i]
        assert x.shape == (3, 224, 224)
        assert box.min() >= 0 and box.max() <= 1
        if has_car:
            assert box[2] > box[0] and box[3] > box[1]
        else:
            assert box.abs().sum() == 0


def test_augmentations_move_box_with_image():
    random.seed(0)
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    img.paste((255, 255, 255), (50, 20, 120, 70))  # white "car" at (50, 20, 120, 70)
    for fn in (hflip, random_crop_keep_box, random_zoom_out):
        for _ in range(5):
            out, box = fn(img, [50.0, 20.0, 120.0, 70.0])
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            assert out.getpixel((x1 + 1, y1 + 1)) == (255, 255, 255), fn.__name__
            assert out.getpixel((x2 - 2, y2 - 2)) == (255, 255, 255), fn.__name__
            assert out.getpixel((x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2)) == (255, 255, 255)


def test_model_and_loss():
    m = CarDetector(pretrained=False)
    boxes, logits = m(torch.randn(3, 3, 224, 224))
    assert boxes.shape == (3, 4) and logits.shape == (3,)
    assert torch.allclose(decode_boxes(boxes)[:, :2], torch.tensor([0.1, 0.1]).expand(3, 2), atol=0.05)
    gt = torch.tensor([[0.1, 0.2, 0.8, 0.9], [0, 0, 0, 0], [0.3, 0.3, 0.6, 0.5]])
    has = torch.tensor([1.0, 0.0, 1.0])
    loss = detection_loss(boxes, logits, gt, has, neg_weight=3.0)
    loss["loss"].backward()
    assert torch.isfinite(loss["loss"])
    # negatives only: box loss must be zero
    loss_neg = detection_loss(boxes.detach(), logits.detach(), gt, torch.zeros(3))
    assert float(loss_neg["giou"]) == 0 and float(loss_neg["l1"]) == 0


def test_iou():
    a = torch.tensor([[0, 0, 1, 1], [0, 0, 2, 2.0]])
    b = torch.tensor([[0, 0, 1, 1], [1, 1, 3, 3.0]])
    assert torch.allclose(box_iou_pairwise(a, b), torch.tensor([1.0, 1 / 7]), atol=1e-5)


def test_freezing():
    m = CarDetector(pretrained=False)
    m.set_trainable_blocks(0)
    assert not any(p.requires_grad for p in m.backbone.parameters())
    m.set_trainable_blocks(3)
    trainable = [i for i, b in enumerate(m.backbone) if any(p.requires_grad for p in b.parameters())]
    assert trainable == [16, 17, 18]
    m.train()
    assert not m.backbone[0].training and m.backbone[18].training


def test_train_and_evaluate(data, tmp_path):
    models = tmp_path / "models"
    run("train.py", "--data-root", data, "--out-dir", models, "--epochs1", "1", "--epochs2", "1",
        "--batch-size", "8", "--workers", "0", "--no-pretrained", "--device", "cpu")
    assert (models / "best.pt").exists()
    history = json.loads((models / "history.json").read_text())
    assert [h["stage"] for h in history] == ["stage1", "stage2"]

    res = tmp_path / "results"
    run("evaluate.py", "--data-root", data, "--checkpoint", models / "best.pt", "--out-dir", res,
        "--workers", "0", "--device", "cpu", "--n-samples", "4", "--threshold", "0.0")
    m = json.loads((res / "metrics.json").read_text())
    assert 0 <= m["localization"]["mean_iou"] <= 1
    assert m["n_images"] == 20 + sum(1 for r in csv.DictReader(open(data / "labels.csv"))
                                     if r["split"] == "test" and r["has_car"] == "0")
    for name in ("results.md", "training_curves.png", "confusion_matrix.png", "test_predictions.png"):
        assert (res / name).exists(), name
