"""Integration tests for segment -> describe -> match pipeline."""

import numpy as np
from numpy.typing import NDArray

from mandorlo.features.descriptor import PieceDescriptorExtractor
from mandorlo.features.matcher import PieceMatcher
from mandorlo.segmentation.piece_segmenter import PieceSegmenter


def test_segment_describe_match_pipeline_returns_ranked_candidates(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    segmenter = PieceSegmenter(min_area=500)
    segmented = segmenter.segment(image_2x3_bgr)

    extractor = PieceDescriptorExtractor()
    descriptors = extractor.describe_pieces(segmented.pieces)

    matcher = PieceMatcher(top_k=3)
    result = matcher.match(descriptors)

    assert len(segmented.pieces) == 6
    assert len(result.by_piece) == 6

    for piece_id, candidates in result.by_piece.items():
        assert len(candidates) <= 3
        assert len(candidates) > 0
        assert all(c.piece_a_id == piece_id for c in candidates)
        assert all(0.0 <= c.score <= 1.0 for c in candidates)


def test_match_order_is_stable_for_same_input(image_2x3_bgr: NDArray[np.uint8]) -> None:
    segmenter = PieceSegmenter(min_area=500)
    descriptors = PieceDescriptorExtractor().describe_pieces(
        segmenter.segment(image_2x3_bgr).pieces
    )

    matcher = PieceMatcher(top_k=3)
    r1 = matcher.match(descriptors)
    r2 = matcher.match(descriptors)

    for piece_id in r1.by_piece:
        ids_1 = [c.piece_b_id for c in r1.by_piece[piece_id]]
        ids_2 = [c.piece_b_id for c in r2.by_piece[piece_id]]
        assert ids_1 == ids_2
