"""Basic preprocessing utilities for puzzle images."""

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray


def to_grayscale(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert a BGR image to grayscale, or return input if already grayscale."""
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        raise ValueError("Expected 2D grayscale or 3D BGR image")
    return cast(NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def normalize_uint8(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Normalize image intensity to full uint8 dynamic range [0, 255]."""
    min_val = float(image.min())
    max_val = float(image.max())
    if max_val <= min_val:
        return np.zeros_like(image, dtype=np.uint8)
    scaled = (image.astype(np.float32) - min_val) * (255.0 / (max_val - min_val))
    out = np.clip(scaled, 0, 255).astype(np.uint8)
    return cast(NDArray[np.uint8], out)


def denoise_gaussian(image: NDArray[np.uint8], ksize: int = 5) -> NDArray[np.uint8]:
    """Apply Gaussian smoothing with an odd kernel size."""
    if ksize <= 0:
        raise ValueError("ksize must be > 0")
    if ksize % 2 == 0:
        raise ValueError("ksize must be odd")
    return cast(NDArray[np.uint8], cv2.GaussianBlur(image, (ksize, ksize), sigmaX=0))
