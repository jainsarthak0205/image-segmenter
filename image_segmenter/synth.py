"""Synthetic segmentation dataset: shapes on background.

Each sample is a 64×64 RGB image plus an integer-class mask of the same
spatial size. Classes:
    0 = background
    1 = circle
    2 = square
    3 = triangle
"""

from __future__ import annotations

import numpy as np

CLASS_NAMES = ["background", "circle", "square", "triangle"]
COLORS = {
    1: (255, 50, 50),    # red    – circle
    2: (50, 255, 50),    # green  – square
    3: (50, 50, 255),    # blue   – triangle
}
IMAGE_SIZE = 64


def _draw_circle(mask: np.ndarray, cx: int, cy: int, radius: int) -> None:
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    mask[inside] = 1


def _draw_square(mask: np.ndarray, cx: int, cy: int, half: int) -> None:
    x0, x1 = max(0, cx - half), min(mask.shape[1], cx + half)
    y0, y1 = max(0, cy - half), min(mask.shape[0], cy + half)
    mask[y0:y1, x0:x1] = 2


def _draw_triangle(mask: np.ndarray, cx: int, cy: int, size: int) -> None:
    """Draw an isoceles triangle with apex at (cx, cy - size) and base at cy."""
    rows = mask.shape[0]
    cols = mask.shape[1]
    for dy in range(0, size + 1):
        y = cy - size + dy
        if not (0 <= y < rows):
            continue
        half_w = int(round(dy * size / max(size, 1) * 0.5))
        x0 = max(0, cx - half_w)
        x1 = min(cols, cx + half_w + 1)
        mask[y, x0:x1] = 3


def _render(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a class mask to an RGB image with the configured class colors."""
    image = rng.integers(low=60, high=120, size=(*mask.shape, 3), dtype=np.uint8)
    for cls, color in COLORS.items():
        sel = mask == cls
        for c in range(3):
            channel = image[..., c]
            channel[sel] = color[c]
            image[..., c] = channel
    # add a touch of noise
    noise = rng.integers(-15, 15, size=image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image


def _generate_one(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.int64)
    n_shapes = int(rng.integers(1, 4))
    for _ in range(n_shapes):
        cls = int(rng.integers(1, 4))
        cx = int(rng.integers(10, IMAGE_SIZE - 10))
        cy = int(rng.integers(10, IMAGE_SIZE - 10))
        size = int(rng.integers(6, 14))
        if cls == 1:
            _draw_circle(mask, cx, cy, size)
        elif cls == 2:
            _draw_square(mask, cx, cy, size)
        else:
            _draw_triangle(mask, cx, cy, size)
    image = _render(mask, rng)
    return image, mask


def generate_dataset(
    *, n_samples: int = 200, random_state: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images, masks)`` arrays.

    ``images`` shape: ``(N, 64, 64, 3)`` uint8.
    ``masks``  shape: ``(N, 64, 64)`` int64.
    """
    rng = np.random.default_rng(random_state)
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for _ in range(n_samples):
        img, m = _generate_one(rng)
        images.append(img)
        masks.append(m)
    return np.stack(images), np.stack(masks)
