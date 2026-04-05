"""Unit tests for piece feature descriptors."""

from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

# Descriptor imports intentionally drive TDD implementation.
from mandorlo.features.descriptor import PieceDescriptorExtractor
from mandorlo.segmentation.piece_segmenter import PieceSegmenter


def test_extract_single_piece_descriptor_has_expected_fields(
    image_2x3_path: Path,
) -> None:
    image = cv2.imread(str(image_2x3_path), cv2.IMREAD_COLOR)
    assert image is not None
    image_u8 = cast(NDArray[np.uint8], image)

    segmenter = PieceSegmenter(min_area=500)
    segmented = segmenter.segment(image_u8)
    assert len(segmented.pieces) == 6

    extractor = PieceDescriptorExtractor()
    descriptor = extractor.describe_piece(segmented.pieces[0])

    assert descriptor.piece_id == segmented.pieces[0].id
    assert descriptor.area > 0.0
    assert descriptor.perimeter > 0.0
    assert descriptor.aspect_ratio > 0.0
    assert descriptor.hu_moments.shape == (7,)
    assert np.isfinite(descriptor.hu_moments).all()


def test_describe_pieces_returns_descriptor_per_piece(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    segmenter = PieceSegmenter(min_area=500)
    segmented = segmenter.segment(image_2x3_bgr)

    extractor = PieceDescriptorExtractor()
    descriptors = extractor.describe_pieces(segmented.pieces)

    assert len(descriptors) == len(segmented.pieces)
    assert {d.piece_id for d in descriptors} == {p.id for p in segmented.pieces}


def test_descriptor_output_is_deterministic_on_same_piece(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    segmenter = PieceSegmenter(min_area=500)
    segmented = segmenter.segment(image_2x3_bgr)
    piece = segmented.pieces[0]

    extractor = PieceDescriptorExtractor()
    d1 = extractor.describe_piece(piece)
    d2 = extractor.describe_piece(piece)

    assert d1.area == d2.area
    assert d1.perimeter == d2.perimeter
    assert d1.aspect_ratio == d2.aspect_ratio
    assert np.allclose(d1.hu_moments, d2.hu_moments)
