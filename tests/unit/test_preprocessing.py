"""Unit tests for preprocessing primitives."""

import numpy as np

from mandorlo.image.preprocessing import denoise_gaussian, normalize_uint8, to_grayscale


def test_to_grayscale_converts_bgr_image_to_2d() -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    image[..., 1] = 120

    gray = to_grayscale(image)

    assert gray.ndim == 2
    assert gray.shape == (20, 30)


def test_normalize_uint8_stretches_dynamic_range() -> None:
    image = np.array([[10, 20], [30, 40]], dtype=np.uint8)

    out = normalize_uint8(image)

    assert out.dtype == np.uint8
    assert out.min() == 0
    assert out.max() == 255


def test_denoise_gaussian_preserves_shape_and_dtype() -> None:
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=(40, 50), dtype=np.uint8)

    out = denoise_gaussian(noisy, ksize=5)

    assert out.shape == noisy.shape
    assert out.dtype == noisy.dtype
