"""Unit tests for baseline piece segmentation on the 2x3 fixture."""

from pathlib import Path

import cv2
import pytest

from mandorlo.segmentation.piece_segmenter import PieceSegmenter


FIXTURE_2X3 = Path(__file__).resolve().parents[1] / "2x3.png"


def test_fixture_2x3_exists() -> None:
    assert FIXTURE_2X3.exists(), f"Missing fixture image: {FIXTURE_2X3}"


def test_segmenter_detects_6_pieces_from_2x3_fixture() -> None:
    image = cv2.imread(str(FIXTURE_2X3), cv2.IMREAD_COLOR)
    assert image is not None

    segmenter = PieceSegmenter(threshold=245, min_area=500)
    result = segmenter.segment(image)

    assert len(result.pieces) == 6
    assert result.binary_mask.shape[:2] == image.shape[:2]


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
def test_segmented_piece_has_non_empty_crop_and_bbox(index: int) -> None:
    image = cv2.imread(str(FIXTURE_2X3), cv2.IMREAD_COLOR)
    assert image is not None

    segmenter = PieceSegmenter(threshold=245, min_area=500)
    result = segmenter.segment(image)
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
