"""Unit tests for baseline piece segmentation on the 2x3 fixture."""

from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from mandorlo.segmentation.piece_segmenter import PieceSegmenter

FIXTURE_2X3 = Path(__file__).resolve().parents[1] / "images" / "2x3.png"


def _read_fixture() -> NDArray[np.uint8]:
    image = cv2.imread(str(FIXTURE_2X3), cv2.IMREAD_COLOR)
    assert image is not None
    return cast(NDArray[np.uint8], image)


def test_fixture_2x3_exists() -> None:
    assert FIXTURE_2X3.exists(), f"Missing fixture image: {FIXTURE_2X3}"


def test_segmenter_detects_6_pieces_from_2x3_fixture() -> None:
    image = _read_fixture()

    segmenter = PieceSegmenter(threshold=245, min_area=500)
    result = segmenter.segment(image)

    assert len(result.pieces) == 6
    assert result.binary_mask.shape[:2] == image.shape[:2]


def test_segmented_piece_has_non_empty_crop_and_bbox() -> None:
    image = _read_fixture()

    segmenter = PieceSegmenter(threshold=245, min_area=500)
    result = segmenter.segment(image)

    for index in range(6):
        piece = result.pieces[index]

        x, y, w, h = piece.bounding_box
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert piece.image_crop.size > 0
        assert piece.contour.shape[0] >= 4


@pytest.mark.xfail(reason="Placeholder for adjacency-aware segmentation checks")
def test_segmentation_preserves_grid_adjacency_placeholder() -> None:
    """Skeleton test for the next step in segmentation validation."""
    assert False
