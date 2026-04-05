"""Integration tests for segment -> describe pipeline on the 2x3 fixture."""

import numpy as np
from numpy.typing import NDArray

from mandorlo.features.descriptor import PieceDescriptorExtractor
from mandorlo.segmentation.piece_segmenter import PieceSegmenter


def test_segment_then_describe_produces_6_piece_descriptors(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    segmenter = PieceSegmenter(min_area=500)
    segmented = segmenter.segment(image_2x3_bgr)

    extractor = PieceDescriptorExtractor()
    descriptors = extractor.describe_pieces(segmented.pieces)

    assert len(segmented.pieces) == 6
    assert len(descriptors) == 6

    for desc in descriptors:
        assert desc.area > 0
        assert desc.perimeter > 0
        assert desc.aspect_ratio > 0
