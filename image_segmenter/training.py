"""Train and evaluate the U-Net."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import mean_iou, per_class_iou, pixel_accuracy
from .model import UNet, UNetConfig


@dataclass
class TrainResult:
    losses: list[float] = field(default_factory=list)
    train_pixel_accuracy: float = float("nan")
    test_pixel_accuracy: float = float("nan")
    train_mean_iou: float = float("nan")
    test_mean_iou: float = float("nan")
    per_class_iou: list[float] = field(default_factory=list)


def _to_image_tensor(images: np.ndarray) -> torch.Tensor:
    arr = images.astype(np.float32) / 255.0
    # (N, H, W, C) -> (N, C, H, W) with imagenet-ish mean centering
    arr = arr.transpose(0, 3, 1, 2)
    return torch.from_numpy(arr - 0.5)


def _to_mask_tensor(masks: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(masks.astype(np.int64))


def train_unet(
    train_images: np.ndarray,
    train_masks: np.ndarray,
    val_images: np.ndarray,
    val_masks: np.ndarray,
    config: UNetConfig,
    *,
    n_epochs: int = 12,
    lr: float = 3e-3,
    batch_size: int = 8,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> tuple[UNet, TrainResult]:
    torch.manual_seed(seed)
    device = torch.device(device)
    model = UNet(config).to(device)

    x_tr = _to_image_tensor(train_images).to(device)
    y_tr = _to_mask_tensor(train_masks).to(device)
    x_va = _to_image_tensor(val_images).to(device)
    y_va = _to_mask_tensor(val_masks).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    result = TrainResult()
    n = x_tr.shape[0]
    t0 = time.time()

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * xb.shape[0]
        avg = total / n
        result.losses.append(avg)
        if verbose:
            print(f"  epoch {epoch:3d}  loss={avg:.4f}  ({time.time() - t0:.1f}s)")

    model.eval()
    with torch.no_grad():
        tr_preds = model(x_tr).argmax(dim=1).cpu().numpy()
        va_preds = model(x_va).argmax(dim=1).cpu().numpy()
    result.train_pixel_accuracy = pixel_accuracy(train_masks, tr_preds)
    result.test_pixel_accuracy = pixel_accuracy(val_masks, va_preds)
    result.train_mean_iou = mean_iou(train_masks, tr_preds, config.n_classes)
    result.test_mean_iou = mean_iou(val_masks, va_preds, config.n_classes)
    pc = per_class_iou(val_masks, va_preds, config.n_classes)
    result.per_class_iou = [None if np.isnan(v) else float(v) for v in pc]
    if verbose:
        print(f"\n  test pixel acc: {result.test_pixel_accuracy:.4f}")
        print(f"  test mean IoU:  {result.test_mean_iou:.4f}")
    return model, result


@torch.no_grad()
def evaluate(
    model: UNet,
    images: np.ndarray,
    masks: np.ndarray,
    *,
    n_classes: int,
    device: str | torch.device = "cpu",
) -> tuple[float, float, list[float]]:
    device = torch.device(device)
    model.eval()
    x = _to_image_tensor(images).to(device)
    preds = model(x).argmax(dim=1).cpu().numpy()
    pa = pixel_accuracy(masks, preds)
    mi = mean_iou(masks, preds, n_classes)
    pc = per_class_iou(masks, preds, n_classes)
    return pa, mi, [None if np.isnan(v) else float(v) for v in pc]
