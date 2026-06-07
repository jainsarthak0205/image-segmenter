"""image_segmenter — small U-Net-style semantic segmentation on synthetic shape images."""

from .synth import generate_dataset, CLASS_NAMES, COLORS
from .model import UNet, UNetConfig
from .metrics import per_class_iou, mean_iou, pixel_accuracy
from .training import train_unet, evaluate, TrainResult

__all__ = [
    "generate_dataset",
    "CLASS_NAMES",
    "COLORS",
    "UNet",
    "UNetConfig",
    "per_class_iou",
    "mean_iou",
    "pixel_accuracy",
    "train_unet",
    "evaluate",
    "TrainResult",
]
__version__ = "0.1.0"
