"""Unit tests for full edge-matrix visualization helpers."""

from typing import List

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.features.matcher import EdgeFeatureExtractor, PairwiseEdgeMatcher
from mandorlo.types_ import MatchingResult
from mandorlo.visualization import EdgeMatrixPlotter


def _build_matching_result(
    image_2x3_bgr: NDArray[np.uint8],
) -> tuple[List[NDArray[np.uint8]], MatchingResult]:
    detector = PieceDetector(min_area=500)
    detection_result = detector.detect(image_2x3_bgr)

    extractor = EdgeFeatureExtractor(n_samples=50)
    edge_features_list = [
        extractor.extract_all_edges(piece) for piece in detection_result.pieces
    ]

    matcher = PairwiseEdgeMatcher(
        length_tolerance=0.15, w_curvature=0.7, w_roughness=0.3
    )
    matching_result = matcher.match_all_edges(
        detection_result.pieces,
        edge_features_list,
        threshold=0.0,
    )
    return detection_result.pieces, matching_result


def test_build_full_edge_matrix_returns_24x24_for_2x3_fixture(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    pieces, matching_result = _build_matching_result(image_2x3_bgr)

    score_matrix, edge_labels = EdgeMatrixPlotter().build_full_edge_matrix(
        pieces,
        matching_result,
    )

    assert score_matrix.shape == (24, 24)
    assert score_matrix.dtype == np.float32
    assert len(edge_labels) == 24
    assert np.allclose(score_matrix, score_matrix.T)
    assert np.allclose(np.diag(score_matrix), 0.0)


def test_plot_full_edge_matrix_returns_figure_and_axes(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    pieces, matching_result = _build_matching_result(image_2x3_bgr)
    score_matrix, edge_labels = EdgeMatrixPlotter().build_full_edge_matrix(
        pieces,
        matching_result,
    )

    fig, ax = EdgeMatrixPlotter().plot_full_edge_matrix(score_matrix, edge_labels)

    assert fig is not None
    assert ax is not None
    assert len(ax.get_xticklabels()) == 24
    assert len(ax.get_yticklabels()) == 24

    plt.close(fig)
