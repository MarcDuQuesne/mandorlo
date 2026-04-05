"""Unit tests for piece detection using the clear 2x3 fixture."""

from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector


def test_detector_finds_6_pieces_in_2x3_fixture(image_2x3_path: Path) -> None:
    image = cv2.imread(str(image_2x3_path), cv2.IMREAD_COLOR)
    assert image is not None
    image_u8 = cast(NDArray[np.uint8], image)

    detector = PieceDetector(min_area=500)
    result = detector.detect(image_u8)

    assert len(result.bounding_boxes) == 6
    assert result.binary_mask.shape[:2] == image_u8.shape[:2]


def test_detector_bounding_boxes_are_valid(image_2x3_bgr: NDArray[np.uint8]) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    for x, y, w, h in result.bounding_boxes:
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert x + w <= image_2x3_bgr.shape[1]
        assert y + h <= image_2x3_bgr.shape[0]
