"""Unit tests for core piece-related dataclasses."""

import numpy as np
import pytest

from mandorlo.types_ import EdgeMatch, Piece, Placement, SolvedPuzzle


def _sample_contour() -> np.ndarray:
    return np.array([[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32)


def _sample_crop() -> np.ndarray:
    return np.zeros((10, 10, 3), dtype=np.uint8)


def test_piece_defaults_and_repr() -> None:
    piece = Piece(id=1, contour=_sample_contour(), image_crop=_sample_crop())

    assert piece.id == 1
    assert piece.bounding_box == (0, 0, 0, 0)
    assert piece.rotation_deg == 0.0
    assert "Piece(id=1" in repr(piece)


def test_edge_match_repr_contains_ids_and_confidence() -> None:
    match = EdgeMatch(
        piece_a_id=0, piece_b_id=2, edge_a="right", edge_b="left", confidence=0.875
    )

    text = repr(match)
    assert "piece_0.right" in text
    assert "piece_2.left" in text
    assert "0.875" in text


def test_placement_repr_is_human_readable() -> None:
    placement = Placement(piece_id=5, x=12.5, y=44.0, rotation_deg=90)

    text = repr(placement)
    assert "piece=5" in text
    assert "rot=90" in text


def test_solved_puzzle_repr_counts_pieces_and_matches() -> None:
    piece = Piece(id=0, contour=_sample_contour(), image_crop=_sample_crop())
    placement = Placement(piece_id=0, x=0.0, y=0.0, rotation_deg=0)
    match = EdgeMatch(
        piece_a_id=0, piece_b_id=1, edge_a="top", edge_b="bottom", confidence=0.5
    )

    solved = SolvedPuzzle(
        pieces={0: piece}, placements={0: placement}, edge_matches=[match]
    )

    text = repr(solved)
    assert "pieces=1" in text
    assert "matches=1" in text


def test_solved_puzzle_from_json_assembly_payload() -> None:
    piece_12 = Piece(id=12, contour=_sample_contour(), image_crop=_sample_crop())
    piece_7 = Piece(id=7, contour=_sample_contour(), image_crop=_sample_crop())
    payload = {
        "assemblies": [
            {
                "assembly_id": 0,
                "score": 318.2,
                "placements": [
                    {"piece_id": 12, "x": 0, "y": 0, "rotation": 90},
                    {"piece_id": 7, "x": 1, "y": 0, "rotation": 180},
                ],
            }
        ]
    }

    solved = SolvedPuzzle.from_json(payload, pieces={12: piece_12, 7: piece_7})

    assert len(solved.placements) == 2
    assert solved.placements[12].x == 0.0
    assert solved.placements[12].rotation_deg == 90.0
    assert solved.placements[7].x == 1.0
    assert solved.metadata["score"] == 318.2
    assert solved.metadata["assembly_id"] == 0


def test_solved_puzzle_from_json_raises_for_missing_placements() -> None:
    with pytest.raises(ValueError):
        SolvedPuzzle.from_json({"assemblies": [{"assembly_id": 0}]})
