"""Unit tests for piece detection visualization helpers."""

import numpy as np
import pytest
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.visualization import PiecePlotter


def test_render_detection_returns_rgb_image(image_2x3_bgr: NDArray[np.uint8]) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    overlay = PiecePlotter().render_detection(image_2x3_bgr, result)

    assert overlay.dtype == np.uint8
    assert overlay.shape == image_2x3_bgr.shape


def test_render_detection_accepts_grayscale_input(
    image_generated_square_gray: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=100)
    result = detector.detect(image_generated_square_gray)

    overlay = PiecePlotter().render_detection(image_generated_square_gray, result)

    assert overlay.dtype == np.uint8
    assert overlay.ndim == 3
    assert overlay.shape[2] == 3


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_render_detection_rejects_invalid_alpha(
    image_2x3_bgr: NDArray[np.uint8], alpha: float
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    with pytest.raises(ValueError):
        PiecePlotter().render_detection(image_2x3_bgr, result, fill_alpha=alpha)
