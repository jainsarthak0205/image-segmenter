"""Command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .model import UNet, UNetConfig
from .synth import CLASS_NAMES, COLORS, generate_dataset
from .training import _to_image_tensor, train_unet


def _cmd_train(args: argparse.Namespace) -> int:
    images, masks = generate_dataset(n_samples=args.n_samples, random_state=args.seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        images, masks, test_size=args.test_size, random_state=args.seed
    )
    print(f"dataset: {len(images)} images ({len(X_tr)} train / {len(X_te)} test)")
    config = UNetConfig(n_classes=len(CLASS_NAMES), base_channels=args.base_channels)
    model, result = train_unet(
        X_tr,
        y_tr,
        X_te,
        y_te,
        config,
        n_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=True,
    )
    print("\n=== Per-class IoU ===")
    for name, iou in zip(CLASS_NAMES, result.per_class_iou):
        iou_str = "n/a" if iou is None else f"{iou:.4f}"
        print(f"  {name:14s} IoU={iou_str}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "class_names": CLASS_NAMES,
            "test_mean_iou": result.test_mean_iou,
        },
        out,
    )
    print(f"\nsaved checkpoint to {out}  (test mean IoU={result.test_mean_iou:.4f})")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    images, masks = generate_dataset(n_samples=args.n_samples, random_state=args.seed)
    print(f"generated {len(images)} synthetic samples")
    print(f"image shape: {images.shape[1:]} | mask shape: {masks.shape[1:]}")
    coverage = {c: int((masks == c).sum()) for c in range(len(CLASS_NAMES))}
    total = sum(coverage.values())
    for c, pixels in coverage.items():
        print(f"  {CLASS_NAMES[c]:14s} pixels={pixels:>9d} ({pixels / total:.2%})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    payload = torch.load(args.model, map_location="cpu", weights_only=False)
    config = UNetConfig(**payload["config"])
    model = UNet(config)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    images, masks = generate_dataset(n_samples=args.n_samples, random_state=args.seed)
    x = _to_image_tensor(images)
    with torch.no_grad():
        preds = model(x).argmax(dim=1).cpu().numpy()
    print(f"predicted on {len(images)} samples")
    for c, name in enumerate(payload.get("class_names", CLASS_NAMES)):
        print(f"  {name:14s} pixels predicted={int((preds == c).sum()):>9d}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image-segmenter",
        description="A small U-Net-style semantic segmenter for shapes on background.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="train on synthetic shapes")
    p_tr.add_argument("--n-samples", type=int, default=200)
    p_tr.add_argument("--test-size", type=float, default=0.2)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--epochs", type=int, default=12)
    p_tr.add_argument("--lr", type=float, default=3e-3)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--base-channels", type=int, default=16)
    p_tr.add_argument("--out", default="unet.pt")
    p_tr.set_defaults(func=_cmd_train)

    p_de = sub.add_parser("demo", help="describe the synthetic dataset without training")
    p_de.add_argument("--n-samples", type=int, default=8)
    p_de.add_argument("--seed", type=int, default=0)
    p_de.set_defaults(func=_cmd_demo)

    p_pr = sub.add_parser("predict", help="load a checkpoint and run on fresh synthetic samples")
    p_pr.add_argument("--model", default="unet.pt")
    p_pr.add_argument("--n-samples", type=int, default=4)
    p_pr.add_argument("--seed", type=int, default=42)
    p_pr.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
