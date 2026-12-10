"""MobileNetV2 backbone + custom box-regression head + objectness (car present) head.

    MobileNetV2 backbone (pretrained on ImageNet)
     +- Global Average Pooling (1280 features)
         +- Dense 256 -> ReLU -> Dropout 0.3          <- custom part
             +- Box head:        Dense 4 -> Sigmoid   (x1, y1, x2, y2 in 0-1)
             +- Objectness head: Dense 1 -> Sigmoid   (probability that a car is present)

The objectness head returns a logit; the sigmoid is applied in the loss
(BCEWithLogits, numerically stable) and at inference time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torchvision.ops import generalized_box_iou_loss


class CarDetector(nn.Module):
    def __init__(self, pretrained: bool = True, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v2(weights=weights).features  # 19 blocks, 1280 channels out
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.neck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.box_head = nn.Linear(hidden, 4)
        self.obj_head = nn.Linear(hidden, 1)
        # Start from a centred box covering 80% of the image instead of a zero-size box
        # (sigmoid(0) = 0.5 for all four coordinates), which gives GIoU a useful gradient.
        nn.init.normal_(self.box_head.weight, std=0.01)
        with torch.no_grad():
            self.box_head.bias.copy_(torch.logit(torch.tensor([0.1, 0.1, 0.9, 0.9])))
        self._n_trainable_blocks = len(self.backbone)

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.neck(self.pool(self.backbone(x)))
        boxes = torch.sigmoid(self.box_head(feats))  # (N, 4) in 0-1
        obj_logits = self.obj_head(feats).squeeze(1)  # (N,)
        return boxes, obj_logits

    # ----------------------------------------------------------------- freezing
    def set_trainable_blocks(self, n: int) -> None:
        """Train only the last n backbone blocks (0 = backbone fully frozen)."""
        n = max(0, min(n, len(self.backbone)))
        self._n_trainable_blocks = n
        first_trainable = len(self.backbone) - n
        for i, block in enumerate(self.backbone):
            for param in block.parameters():
                param.requires_grad = i >= first_trainable
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen blocks keep their ImageNet BatchNorm statistics.
        first_trainable = len(self.backbone) - self._n_trainable_blocks
        for i, block in enumerate(self.backbone):
            if i < first_trainable:
                block.eval()
        return self


def decode_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """Order raw sigmoid outputs so that x1 <= x2 and y1 <= y2."""
    x1 = torch.minimum(boxes[:, 0], boxes[:, 2])
    x2 = torch.maximum(boxes[:, 0], boxes[:, 2])
    y1 = torch.minimum(boxes[:, 1], boxes[:, 3])
    y2 = torch.maximum(boxes[:, 1], boxes[:, 3])
    return torch.stack([x1, y1, x2, y2], dim=1)


def box_iou_pairwise(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """IoU between a[i] and b[i] (boxes as x1, y1, x2, y2)."""
    ix1 = torch.maximum(a[:, 0], b[:, 0])
    iy1 = torch.maximum(a[:, 1], b[:, 1])
    ix2 = torch.minimum(a[:, 2], b[:, 2])
    iy2 = torch.minimum(a[:, 3], b[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    return inter / (area_a + area_b - inter + eps)


def detection_loss(
    pred_boxes: torch.Tensor,
    obj_logits: torch.Tensor,
    gt_boxes: torch.Tensor,
    has_car: torch.Tensor,
    neg_weight: float = 1.0,
    lambda_box: float = 2.0,
    l1_beta: float = 0.05,
) -> dict[str, torch.Tensor]:
    """BCE(objectness) + lambda * (Smooth-L1 + GIoU)(box).

    The box loss is computed only on images that contain a car; negatives train only
    the objectness head. `neg_weight` up-weights negatives to balance the classes.
    """
    weights = torch.where(has_car > 0.5, torch.ones_like(has_car), torch.full_like(has_car, neg_weight))
    obj_loss = (F.binary_cross_entropy_with_logits(obj_logits, has_car, reduction="none") * weights).sum()
    obj_loss = obj_loss / weights.sum()

    pos = has_car > 0.5
    if pos.any():
        pb = decode_boxes(pred_boxes[pos].float())
        gb = gt_boxes[pos].float()
        l1 = F.smooth_l1_loss(pb, gb, beta=l1_beta)
        giou = generalized_box_iou_loss(pb, gb, reduction="mean")
    else:
        l1 = giou = pred_boxes.sum() * 0.0
    total = obj_loss + lambda_box * (l1 + giou)
    return {"loss": total, "obj": obj_loss.detach(), "l1": l1.detach(), "giou": giou.detach()}


def build_model_from_checkpoint(ckpt: dict) -> CarDetector:
    cfg = ckpt.get("config", {})
    model = CarDetector(pretrained=False, hidden=cfg.get("hidden", 256), dropout=cfg.get("dropout", 0.3))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ImageNet classes that count as "a car" in the Stanford Cars sense (cars, SUVs, vans, pickups)
# plus car parts that only appear on cars. Buses, trucks and trains are left out.
IMAGENET_CAR_CLASSES = {
    407: "ambulance", 436: "beach wagon", 468: "cab", 475: "car mirror", 479: "car wheel",
    511: "convertible", 581: "grille", 609: "jeep", 627: "limousine", 654: "minibus", 656: "minivan",
    661: "Model T", 675: "moving van", 717: "pickup", 734: "police van", 751: "racer", 817: "sports car",
}


class ImageNetCarScorer(nn.Module):
    """P(car) from the original ImageNet MobileNetV2 classifier: the summed probability of the
    car classes above. Needs no training; takes the same normalised input as CarDetector."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        self.register_buffer("car_idx", torch.tensor(sorted(IMAGENET_CAR_CLASSES)), persistent=False)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x).float(), dim=1)[:, self.car_idx].sum(dim=1)
