"""End-to-end demo: generate synthetic shapes, train U-Net, report per-class IoU."""

from __future__ import annotations

from sklearn.model_selection import train_test_split

from image_segmenter import (
    CLASS_NAMES,
    UNetConfig,
    generate_dataset,
    train_unet,
)


def main() -> None:
    images, masks = generate_dataset(n_samples=300, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(images, masks, test_size=0.2, random_state=0)
    print(f"dataset: {len(images)} images ({len(X_tr)} train / {len(X_te)} test)")

    config = UNetConfig(n_classes=len(CLASS_NAMES), base_channels=16)
    _, result = train_unet(
        X_tr, y_tr, X_te, y_te, config, n_epochs=15, lr=3e-3, batch_size=8, seed=0, verbose=True
    )

    print("\n=== Per-class IoU ===")
    for name, iou in zip(CLASS_NAMES, result.per_class_iou):
        iou_str = "n/a" if iou is None else f"{iou:.4f}"
        print(f"  {name:14s} IoU={iou_str}")
    print(f"\nmean IoU: {result.test_mean_iou:.4f}  pixel acc: {result.test_pixel_accuracy:.4f}")


if __name__ == "__main__":
    main()
