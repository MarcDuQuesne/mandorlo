"""Unit tests for piece detection using the clear 2x3 fixture."""

import cv2

from mandorlo.detection.piece_detector import PieceDetector


def test_detector_finds_6_pieces_in_2x3_fixture(image_2x3_path) -> None:
    image = cv2.imread(str(image_2x3_path), cv2.IMREAD_COLOR)
    assert image is not None

    detector = PieceDetector(min_area=500)
    result = detector.detect(image)

    assert len(result.bounding_boxes) == 6
    assert result.binary_mask.shape[:2] == image.shape[:2]


def test_detector_bounding_boxes_are_valid(image_2x3_bgr) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    for x, y, w, h in result.bounding_boxes:
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert x + w <= image_2x3_bgr.shape[1]
        assert y + h <= image_2x3_bgr.shape[0]
