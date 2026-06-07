"""Segmentation metrics: per-class IoU, mean IoU, pixel accuracy."""

from __future__ import annotations

import numpy as np


def per_class_iou(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> np.ndarray:
    """Return an ``(n_classes,)`` array of IoU per class.

    Classes that don't appear in either ``y_true`` or ``y_pred`` get
    ``nan`` so they're easy to skip in the mean.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    ious = np.full(n_classes, np.nan, dtype=np.float64)
    for c in range(n_classes):
        true_c = y_true == c
        pred_c = y_pred == c
        union = np.logical_or(true_c, pred_c).sum()
        if union == 0:
            continue
        inter = np.logical_and(true_c, pred_c).sum()
        ious[c] = inter / union
    return ious


def mean_iou(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    ious = per_class_iou(y_true, y_pred, n_classes)
    finite = ious[~np.isnan(ious)]
    return float(finite.mean()) if finite.size else 0.0


def pixel_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float((y_true == y_pred).mean())
