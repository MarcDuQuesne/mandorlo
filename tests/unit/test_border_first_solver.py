"""Unit tests for border-first puzzle solver flow."""

import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.features.matcher import EdgeFeatureExtractor, PairwiseEdgeMatcher
from mandorlo.matching.solver import BorderFirstSolver
from mandorlo.types_ import EdgeFeatures, MatchingResult, Piece


def _prepare_pipeline_inputs(
    image_2x3_bgr: NDArray[np.uint8],
) -> tuple[list[Piece], list[dict[str, EdgeFeatures]], MatchingResult]:
    detector = PieceDetector(min_area=500)
    detection = detector.detect(image_2x3_bgr)

    pieces = detection.pieces
    extractor = EdgeFeatureExtractor(flat_threshold=0.03)
    edge_features_list = [extractor.extract_all_edges(p) for p in pieces]

    matcher = PairwiseEdgeMatcher(
        length_tolerance=0.15, w_curvature=0.7, w_roughness=0.3
    )
    matching_result = matcher.match_all_edges(pieces, edge_features_list, threshold=0.0)

    return pieces, edge_features_list, matching_result


def test_solver_identifies_corner_and_border_pieces(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    pieces, edge_features_list, matching_result = _prepare_pipeline_inputs(
        image_2x3_bgr
    )

    solver = BorderFirstSolver()
    run = solver.solve(
        pieces=pieces,
        edge_features_list=edge_features_list,
        matching_result=matching_result,
    )

    assert len(run.corner_piece_ids) == 4
    assert len(run.border_piece_ids) == 6
    assert len(run.interior_piece_ids) == 0


def test_solver_assembles_outer_border_loop(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    pieces, edge_features_list, matching_result = _prepare_pipeline_inputs(
        image_2x3_bgr
    )

    solver = BorderFirstSolver()
    run = solver.solve(
        pieces=pieces,
        edge_features_list=edge_features_list,
        matching_result=matching_result,
    )

    assert len(run.border_loop_piece_ids) == 6
    assert len(set(run.border_loop_piece_ids)) == 6
    assert run.border_loop_piece_ids[0] in run.corner_piece_ids


def test_solver_infers_grid_dimensions_from_border(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    pieces, edge_features_list, matching_result = _prepare_pipeline_inputs(
        image_2x3_bgr
    )

    solver = BorderFirstSolver()
    run = solver.solve(
        pieces=pieces,
        edge_features_list=edge_features_list,
        matching_result=matching_result,
    )

    assert run.inferred_rows * run.inferred_cols == len(pieces)
    assert {run.inferred_rows, run.inferred_cols} == {2, 3}


def test_solver_places_all_pieces_and_records_steps(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    pieces, edge_features_list, matching_result = _prepare_pipeline_inputs(
        image_2x3_bgr
    )

    solver = BorderFirstSolver()
    run = solver.solve(
        pieces=pieces,
        edge_features_list=edge_features_list,
        matching_result=matching_result,
    )

    assert run.puzzle.grid is not None
    assert run.puzzle.grid.is_complete() is True
    assert len(run.steps) >= 4
    assert any("corner" in s.lower() for s in run.steps)
    assert any("border" in s.lower() for s in run.steps)
    assert any("infer" in s.lower() for s in run.steps)
    assert any("interior" in s.lower() for s in run.steps)
