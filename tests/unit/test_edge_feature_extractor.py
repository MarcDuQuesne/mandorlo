"""Unit tests for EdgeFeatureExtractor."""

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.features.edge_extractor import EdgeFeatureExtractor
from mandorlo.types_ import EdgeType


def test_square_outline_all_four_edges_are_flat(
    image_generated_square_gray: NDArray[np.uint8],
) -> None:
    """A perfect square contour must produce FLAT on every edge."""

    detector = PieceDetector(min_area=100)
    detection_result = detector.detect(cv2.bitwise_not(image_generated_square_gray))

    assert (
        len(detection_result.pieces) == 1
    ), f"Expected exactly one piece detected, got {len(detection_result.pieces)}"

    piece = detection_result.pieces[0]
    extractor = EdgeFeatureExtractor(flat_threshold=0.03)
    edges = extractor.extract_all_edges(piece)

    for name in ["top", "right", "bottom", "left"]:
        assert (
            edges[name].edge_type == EdgeType.FLAT
        ), f"Expected FLAT on {name} edge, got {edges[name].edge_type}"


def test_square_outline_3_keys_1_hole(
    image_3_keys_1_hole_bgr: NDArray[np.uint8],
) -> None:
    """3-keys-1-hole contour must produce 3 OUTWARD and 1 INWARD edges."""

    detector = PieceDetector(min_area=100)
    detection_result = detector.detect(cv2.bitwise_not(image_3_keys_1_hole_bgr))

    assert (
        len(detection_result.pieces) == 1
    ), f"Expected exactly one piece detected, got {len(detection_result.pieces)}"

    piece = detection_result.pieces[0]
    extractor = EdgeFeatureExtractor(flat_threshold=0.03)
    edges = extractor.extract_all_edges(piece)

    edge_types = [edge.edge_type for edge in edges.values()]
    assert edge_types.count(EdgeType.OUTWARD) == 3
    assert edge_types.count(EdgeType.INWARD) == 1


# def test_extract_all_edges_returns_four_named_entries() -> None:
#     piece = _make_square_piece()
#     extractor = EdgeFeatureExtractor()
#     edges = extractor.extract_all_edges(piece)

#     assert set(edges.keys()) == {"top", "right", "bottom", "left"}
#     assert len(edges) == 4


# def test_edge_features_carry_correct_piece_id_and_edge_name() -> None:
#     piece = _make_square_piece(piece_id=42)
#     extractor = EdgeFeatureExtractor()
#     feat = extractor.extract_edge(piece, "right")

#     assert feat.piece_id == 42
#     assert feat.edge_name == "right"


# def test_edge_length_matches_chord() -> None:
#     size = 100
#     piece = _make_square_piece(size=size)
#     extractor = EdgeFeatureExtractor()
#     feat = extractor.extract_edge(piece, "top")

#     assert abs(feat.length - size) < 1.0


# def test_extract_edge_raises_on_invalid_edge_name() -> None:
#     piece = _make_square_piece()
#     extractor = EdgeFeatureExtractor()

#     with pytest.raises(ValueError, match="Invalid edge_name"):
#         extractor.extract_edge(piece, "diagonal")


# def test_extract_edge_raises_when_corners_not_set() -> None:
#     piece = _make_square_piece()
#     piece.corners = None
#     extractor = EdgeFeatureExtractor()

#     with pytest.raises(ValueError, match="corner"):
#         extractor.extract_edge(piece, "top")


# def test_piece_with_outward_tab_top_edge_is_not_flat() -> None:
#     """An edge with a protruding bump must not be classified as FLAT."""
#     piece = _make_piece_with_bump(bump_height=15)
#     extractor = EdgeFeatureExtractor()
#     feat = extractor.extract_edge(piece, "top")

#     assert feat.edge_type != EdgeType.FLAT


# def test_piece_with_blank_top_edge_is_not_flat() -> None:
#     """An edge with an indented blank must not be classified as FLAT."""
#     piece = _make_piece_with_blank(blank_depth=15)
#     extractor = EdgeFeatureExtractor()
#     feat = extractor.extract_edge(piece, "top")

#     assert feat.edge_type != EdgeType.FLAT


# def test_tab_and_blank_have_opposite_edge_types() -> None:
#     """A protruding tab and its matching blank must have opposite EdgeType values."""
#     tab_piece = _make_piece_with_bump(bump_height=15, piece_id=0)
#     blank_piece = _make_piece_with_blank(blank_depth=15, piece_id=1)

#     extractor = EdgeFeatureExtractor()
#     tab_type = extractor.extract_edge(tab_piece, "top").edge_type
#     blank_type = extractor.extract_edge(blank_piece, "top").edge_type

#     assert tab_type != EdgeType.FLAT
#     assert blank_type != EdgeType.FLAT
#     assert tab_type != blank_type


# def test_non_top_edges_of_bump_piece_remain_flat() -> None:
#     """Only the bumped edge should be non-FLAT; the other three stay straight."""
#     piece = _make_piece_with_bump(bump_height=15)
#     extractor = EdgeFeatureExtractor()
#     edges = extractor.extract_all_edges(piece)

#     for name in ["right", "bottom", "left"]:
#         assert edges[name].edge_type == EdgeType.FLAT, (
#             f"Expected FLAT on {name}, got {edges[name].edge_type}"
#         )


# def test_flat_threshold_zero_classifies_any_bump_as_non_flat() -> None:
#     """With flat_threshold=0 every edge with any deviation must be non-FLAT."""
#     # Use a very small bump that the default threshold would ignore
#     piece = _make_piece_with_bump(bump_height=1)
#     extractor_default = EdgeFeatureExtractor(flat_threshold=0.05)
#     extractor_strict = EdgeFeatureExtractor(flat_threshold=0.0)

#     feat_default = extractor_default.extract_edge(piece, "top")
#     feat_strict = extractor_strict.extract_edge(piece, "top")

#     # strict threshold catches the tiny bump; default may or may not
#     assert feat_strict.edge_type != EdgeType.FLAT
#     # The default must not be more sensitive than strict
#     if feat_default.edge_type == EdgeType.FLAT:
#         assert feat_strict.edge_type != EdgeType.FLAT


# def test_curvature_profile_shape_is_n_samples() -> None:
#     piece = _make_square_piece()
#     n = 30
#     extractor = EdgeFeatureExtractor(n_samples=n)
#     feat = extractor.extract_edge(piece, "top")

#     assert feat.curvature_profile.shape == (n,)


# def test_contour_points_are_float32() -> None:
#     piece = _make_square_piece()
#     extractor = EdgeFeatureExtractor()
#     feat = extractor.extract_edge(piece, "left")

#     assert feat.contour_points.dtype == np.float32
#     assert feat.contour_points.ndim == 2
#     assert feat.contour_points.shape[1] == 2
