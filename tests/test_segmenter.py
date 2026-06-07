"""Tests: synth dataset, metrics, model forward, training smoke run."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.model_selection import train_test_split

from image_segmenter import (
    CLASS_NAMES,
    UNet,
    UNetConfig,
    generate_dataset,
    mean_iou,
    pixel_accuracy,
    per_class_iou,
    train_unet,
)
from image_segmenter.cli import main as cli_main


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n_samples=40, random_state=0)


def test_generate_dataset_shape(dataset):
    images, masks = dataset
    assert images.shape == (40, 64, 64, 3)
    assert images.dtype == np.uint8
    assert masks.shape == (40, 64, 64)
    # at least 3 classes (background + something) per dataset
    assert len(set(np.unique(masks).tolist())) >= 3


def test_generate_dataset_background_is_majority(dataset):
    _, masks = dataset
    # by construction shapes are small, so most pixels should be background
    bg_fraction = float((masks == 0).mean())
    assert bg_fraction > 0.7


def test_pixel_accuracy_perfect_and_chance():
    y = np.array([[0, 1], [2, 3]])
    assert pixel_accuracy(y, y) == 1.0
    wrong = np.array([[1, 1], [2, 3]])
    assert pixel_accuracy(y, wrong) == 0.75


def test_per_class_iou_basic():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])
    iou = per_class_iou(y_true, y_pred, n_classes=4)
    # class 0: TP=1, FP=0, FN=1 -> IoU = 1/2
    assert iou[0] == pytest.approx(0.5)
    # class 1: TP=2, FP=1, FN=0 -> IoU = 2/3
    assert iou[1] == pytest.approx(2 / 3)
    # class 2: TP=1, FP=0, FN=0 -> IoU = 1
    assert iou[2] == pytest.approx(1.0)
    # class 3 doesn't appear -> NaN
    assert np.isnan(iou[3])


def test_mean_iou_skips_absent_classes():
    y_true = np.array([0, 0, 1])
    y_pred = np.array([0, 0, 1])
    # only classes 0 and 1 appear; both perfect -> mean = 1.0
    assert mean_iou(y_true, y_pred, n_classes=4) == 1.0


def test_unet_forward_shape():
    config = UNetConfig(n_classes=4, base_channels=8)
    model = UNet(config)
    x = torch.zeros((2, 3, 64, 64))
    logits = model(x)
    assert logits.shape == (2, 4, 64, 64)


def test_unet_parameter_count_reasonable():
    model = UNet(UNetConfig(n_classes=4, base_channels=16))
    n = model.num_parameters()
    assert 5_000 < n < 500_000


def test_train_unet_lowers_loss_and_clears_chance(dataset):
    images, masks = dataset
    X_tr, X_te, y_tr, y_te = train_test_split(
        images, masks, test_size=0.25, random_state=0
    )
    config = UNetConfig(n_classes=len(CLASS_NAMES), base_channels=8)
    _, result = train_unet(
        X_tr,
        y_tr,
        X_te,
        y_te,
        config,
        n_epochs=8,
        lr=3e-3,
        batch_size=4,
        seed=0,
    )
    assert result.losses[-1] < result.losses[0]
    # background is ~80%+ so a trivial classifier hits ~0.8 pixel acc;
    # a working model should beat that
    assert result.test_pixel_accuracy > 0.85
    # mean IoU is averaged across classes — 4-class baseline trivial pred ~ 0.2
    assert result.test_mean_iou > 0.3


def test_cli_demo(capsys):
    rc = cli_main(["demo", "--n-samples", "8"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "background" in out and "circle" in out


def test_class_names_canonical():
    assert CLASS_NAMES == ["background", "circle", "square", "triangle"]
