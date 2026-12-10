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

from dataset import (CarDetectionDataset, box_from_unit, box_to_unit, degrade, hflip,  # noqa: E402
                     occlude_with_patch, paste_on_background, preprocess, random_crop_keep_box,
                     random_zoom_out)
from make_fake_dataset import make, make_classes_layout  # noqa: E402
from prepare_data import background_patch, read_annotations  # noqa: E402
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


def test_classes_folder_layout_with_background_negatives(tmp_path):
    root = make_classes_layout(tmp_path / "Stanford Dataset", n_train=40, n_test=20)
    run("prepare_data.py", "--data-root", root, "--background-negatives", "20")
    rows = list(csv.DictReader(open(root / "labels.csv")))
    cars = [r for r in rows if r["has_car"] == "1"]
    negs = [r for r in rows if r["has_car"] == "0"]
    assert len(cars) == 60
    assert sum(r["split"] == "test" for r in cars) == 20
    assert all("/train/Model" in r["filename"] or "/test/Model" in r["filename"] for r in cars)
    assert 10 <= len(negs) <= 20 and {r["split"] for r in negs} <= {"train", "val", "test"}
    for r in negs:
        assert r["filename"].startswith(f"background_negatives/{r['split']}/")
        assert (root / r["filename"]).exists()
    # each patch comes from an image of the same split (no leakage into the test set)
    car_split = {Path(r["filename"]).stem + "|" + r["filename"].split("/")[2]: r["split"] for r in cars}
    for r in negs:
        stem = Path(r["filename"]).stem.removesuffix("_bg")
        source_split = "test" if r["split"] == "test" else "train"
        assert any(k.startswith(stem + "|" + source_split) for k in car_split)
    # running it again regenerates the same patches instead of piling up files
    run("prepare_data.py", "--data-root", root, "--background-negatives", "20")
    assert len(list((root / "background_negatives").rglob("*.jpg"))) == len(negs)


def test_background_patch_never_overlaps_the_car():
    rng = random.Random(1)
    for _ in range(500):
        w, h = rng.randint(100, 1000), rng.randint(100, 800)
        x1, y1 = rng.uniform(0, w * 0.8), rng.uniform(0, h * 0.8)
        box = (x1, y1, rng.uniform(x1 + 5, w), rng.uniform(y1 + 5, h))
        p = background_patch(w, h, box, rng)
        if p is None:
            continue
        px1, py1, px2, py2 = p
        assert 0 <= px1 < px2 <= w and 0 <= py1 < py2 <= h
        assert min(px2 - px1, py2 - py1) >= 63
        assert max(px2 - px1, py2 - py1) / min(px2 - px1, py2 - py1) <= 2.05
        overlap_w = min(px2, box[2]) - max(px1, box[0])
        overlap_h = min(py2, box[3]) - max(py1, box[1])
        assert overlap_w <= 0 or overlap_h <= 0
    assert background_patch(300, 200, (0, 0, 300, 200), rng) is None  # car fills the image


def test_csv_annotations_are_converted_like_mat(tmp_path):
    f = tmp_path / "anno_train.csv"
    f.write_text("00001.jpg,39,116,569,375,14\n00002.jpg,36,116,868,587,3\n")
    assert read_annotations(f)[0] == {"fname": "00001.jpg", "x1": 38.0, "y1": 115.0, "x2": 569.0, "y2": 375.0}
    f.write_text("fname,x1,y1,x2,y2,class\n00001.jpg,39,116,569,375,14\n")  # header is skipped
    assert len(read_annotations(f)) == 1


def test_hard_negatives_come_from_vehicle_categories(tmp_path):
    root = make(tmp_path / "d", n_train=20, n_test=10, n_neg=10)
    run("prepare_data.py", "--data-root", root, "--n-negatives", "4", "--n-hard-negatives", "5")
    negs = [r["filename"] for r in csv.DictReader(open(root / "labels.csv")) if r["has_car"] == "0"]
    assert len(negs) == 9 and len(set(negs)) == 9  # no image used twice
    assert sum("/Motorbikes/" in f for f in negs) >= 5
    assert not any("car_side" in f for f in negs)


def test_occlusion_and_degrade_keep_size_and_box():
    random.seed(3)
    img = Image.new("RGB", (200, 100), (255, 255, 255))
    src = Image.new("RGB", (80, 60), (0, 128, 0))
    box = [40.0, 20.0, 160.0, 90.0]
    for _ in range(20):
        out = occlude_with_patch(img, box, src)
        assert out.size == img.size
        green = [(x, y) for x in range(0, 200, 2) for y in range(0, 100, 2) if out.getpixel((x, y)) == (0, 128, 0)]
        assert green, "something must be pasted"
        assert all(40 <= x < 160 and 20 <= y < 90 for x, y in green), "patch must stay inside the box"
        assert degrade(img).size == img.size


def test_dataset_outputs(data):
    ds = CarDetectionDataset(data / "labels.csv", data, "train", train=True)
    assert ds.augment.backgrounds, "negatives should be used as paste backgrounds"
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


def test_paste_on_background_box_matches_car():
    random.seed(0)
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    img.paste((255, 255, 255), (50, 20, 120, 70))
    bg = Image.new("RGB", (300, 120), (0, 0, 255))
    for _ in range(20):
        out, box = paste_on_background(img, [50.0, 20.0, 120.0, 70.0], bg)
        x1, y1, x2, y2 = (int(v) for v in box)
        assert 0 <= x1 < x2 <= out.size[0] and 0 <= y1 < y2 <= out.size[1]
        assert out.getpixel(((x1 + x2) // 2, (y1 + y2) // 2)) == (255, 255, 255)
        assert out.getpixel((x1 - 1, y1)) == (0, 0, 255) if x1 > 0 else True


@pytest.mark.parametrize("mode", ["letterbox", "stretch"])
@pytest.mark.parametrize("size", [(400, 200), (200, 400), (300, 300), (1023, 77)])
def test_box_round_trip_and_alignment(mode, size):
    w, h = size
    box = [w * 0.2, h * 0.3, w * 0.7, h * 0.9]
    unit = box_to_unit(box, w, h, 224, mode)
    assert all(0 <= v <= 1 for v in unit)
    back = box_from_unit(unit, w, h, 224, mode)
    assert all(abs(a - b) < 1e-6 * max(w, h) + 1e-6 for a, b in zip(box, back))
    # the box lands on the same pixels in the model input
    img = Image.new("RGB", size, (0, 0, 0))
    img.paste((255, 255, 255), tuple(int(round(v)) for v in box))
    x = preprocess(img, 224, mode)
    cx, cy = int((unit[0] + unit[2]) / 2 * 224), int((unit[1] + unit[3]) / 2 * 224)
    assert x[:, cy, cx].mean() > 1.5  # white after normalisation
    if mode == "letterbox" and w != h:
        assert x[:, 0, 0].abs().max() < 0.02 or x[:, 223, 223].abs().max() < 0.02  # mean-colour padding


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


def test_choose_threshold_prefers_finding_cars():
    import numpy as np
    from tune_threshold import choose_threshold

    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    val_cars = np.array([0.99] * 95 + [0.45, 0.40, 0.30, 0.20, 0.10])
    val_neg = np.array([0.01] * 90 + [0.12, 0.18, 0.22, 0.28, 0.33, 0.6, 0.7, 0.8, 0.9, 0.95])
    t, _ = choose_threshold([val_cars], [val_neg], 0.95, thresholds)
    # 0.30 would let 6% of no-car images through; 0.35 and 0.40 both find 97 cars -> the safer 0.40
    assert t == 0.40
    t, _ = choose_threshold([val_cars], [val_neg], 0.90, thresholds)
    assert t == 0.10  # a looser false-alarm budget lets every car through
    t, _ = choose_threshold([val_cars], [np.array([0.99])], 0.95, thresholds)
    assert t is None  # impossible target
