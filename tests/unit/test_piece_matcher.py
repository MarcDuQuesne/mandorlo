"""Unit tests for baseline piece matcher."""

import numpy as np

from mandorlo.features.descriptor import PieceDescriptor
from mandorlo.features.matcher import PieceMatcher


def _descriptor(
    piece_id: int,
    area: float,
    perimeter: float,
    aspect_ratio: float,
    hu_fill: float,
) -> PieceDescriptor:
    return PieceDescriptor(
        piece_id=piece_id,
        area=area,
        perimeter=perimeter,
        aspect_ratio=aspect_ratio,
        hu_moments=np.full((7,), hu_fill, dtype=np.float64),
    )


def test_score_pair_is_in_unit_interval() -> None:
    a = _descriptor(0, 100.0, 60.0, 1.0, 0.001)
    b = _descriptor(1, 110.0, 65.0, 1.1, 0.002)

    matcher = PieceMatcher()
    candidate = matcher.score_pair(a, b)

    assert 0.0 <= candidate.score <= 1.0
    assert 0.0 <= candidate.shape_score <= 1.0
    assert 0.0 <= candidate.hu_score <= 1.0


def test_identical_descriptors_score_higher_than_different_ones() -> None:
    a = _descriptor(0, 100.0, 60.0, 1.0, 0.001)
    b_same = _descriptor(1, 100.0, 60.0, 1.0, 0.001)
    b_diff = _descriptor(2, 500.0, 200.0, 2.5, 0.5)

    matcher = PieceMatcher()
    same_score = matcher.score_pair(a, b_same).score
    diff_score = matcher.score_pair(a, b_diff).score

    assert same_score > diff_score


def test_match_produces_top_k_candidates_per_piece_and_is_deterministic() -> None:
    descriptors = [
        _descriptor(0, 100.0, 60.0, 1.0, 0.001),
        _descriptor(1, 100.0, 60.0, 1.0, 0.001),
        _descriptor(2, 100.0, 60.0, 1.0, 0.001),
        _descriptor(3, 100.0, 60.0, 1.0, 0.001),
    ]

    matcher = PieceMatcher(top_k=2)
    result_a = matcher.match(descriptors)
    result_b = matcher.match(descriptors)

    assert set(result_a.by_piece.keys()) == {0, 1, 2, 3}
    assert all(len(v) == 2 for v in result_a.by_piece.values())

    # Deterministic candidate ordering across repeated runs.
    for piece_id in result_a.by_piece:
        a_neighbors = [c.piece_b_id for c in result_a.by_piece[piece_id]]
        b_neighbors = [c.piece_b_id for c in result_b.by_piece[piece_id]]
        assert a_neighbors == b_neighbors
