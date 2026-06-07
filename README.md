# image-segmenter

A compact U-Net-style semantic segmentation network in PyTorch, trained
end-to-end on a synthetic dataset of geometric shapes on a noisy
background. Four classes — `background`, `circle`, `square`,
`triangle` — and per-pixel cross-entropy with per-class IoU evaluation.

## Why a synthetic dataset

Real segmentation datasets are gigabytes large and slow to iterate
against. A controlled synthetic generator lets the architecture, the
loss, the metrics, and the CLI all stay honest: per-class IoU jumps
sharply once the model actually learns to distinguish circles from
squares, and tests can demand specific numerical thresholds that hold
across machines.

The interface itself is unchanged for real data — feed your own
`(images, masks)` arrays to `train_unet(...)` and the rest of the
project works the same.

## Install

```bash
pip install -r requirements.txt        # numpy + torch + sklearn
pip install -r requirements-dev.txt    # + pytest
```

## Quick start

Train on the synthetic shapes dataset:

```bash
python -m image_segmenter train --n-samples 300 --epochs 15
```

```
dataset: 300 images (240 train / 60 test)
  epoch   1  loss=0.6814  ...
  epoch  15  loss=0.0431  ...

  test pixel acc: 0.9783
  test mean IoU:  0.7421

=== Per-class IoU ===
  background      IoU=0.9826
  circle          IoU=0.7204
  square          IoU=0.6985
  triangle        IoU=0.5671

saved checkpoint to unet.pt  (test mean IoU=0.7421)
```

(your numbers will vary — small models on small datasets are noisy)

Quick dataset inspection without any training:

```bash
python -m image_segmenter demo
```

Run a saved checkpoint on fresh samples:

```bash
python -m image_segmenter predict --model unet.pt --n-samples 4
```

## Python API

```python
from sklearn.model_selection import train_test_split
from image_segmenter import (
    CLASS_NAMES,
    UNetConfig,
    generate_dataset,
    train_unet,
)

images, masks = generate_dataset(n_samples=300, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(images, masks, test_size=0.2, random_state=0)

config = UNetConfig(n_classes=len(CLASS_NAMES), base_channels=16)
model, result = train_unet(X_tr, y_tr, X_te, y_te, config, n_epochs=15)
print("mean IoU:", result.test_mean_iou)
```

## The model

A small symmetric encoder-decoder with skip connections (the U-Net
shape). Defaults give ~70k parameters; bump `base_channels` for more
capacity.

```
input: (B, 3, 64, 64)
   ↓
DoubleConv 3 → 16    ┐
   ↓ maxpool         │
DoubleConv 16 → 32   ┤  skip connections
   ↓ maxpool         │
DoubleConv 32 → 64 (bottleneck)
   ↑ ConvTranspose2d (×2)
DoubleConv 64 → 32   ┘
   ↑ ConvTranspose2d (×2)
DoubleConv 32 → 16
   ↓
1×1 Conv → 4 logits per pixel
```

Each `DoubleConv` is `Conv-BN-ReLU-Conv-BN-ReLU`. Loss is per-pixel
cross-entropy. Optimizer is Adam (lr=3e-3, weight_decay=1e-4). Gradient
clipping at 1.0.

## Metrics

- **Pixel accuracy** — fraction of pixels with the correct class.
  Easy to game with imbalanced classes (background is ~80% of pixels
  here), so it's the floor, not the ceiling.
- **Per-class IoU** — `|true ∩ pred| / |true ∪ pred|` for each class.
  Classes that don't appear in either prediction or ground truth get
  `nan` and are skipped from the mean.
- **Mean IoU** — the average of all non-`nan` per-class IoUs. This is
  the metric you actually report.

## Tests

```bash
pytest
```

10 tests covering: synth dataset shape and class balance, pixel
accuracy correctness, per-class IoU on a hand-built example with the
unseen-class NaN behavior, mean IoU skipping absent classes, U-Net
forward output shape, parameter count sanity, a smoke training run
that lowers the loss and clears the pixel-accuracy + mean-IoU floors,
canonical class names, and the demo CLI.

## License

MIT — see [LICENSE](LICENSE).
