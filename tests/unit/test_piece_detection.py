"""Unit tests for piece detection using the clear 2x3 fixture."""

from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector


def test_detector_finds_6_pieces_in_2x3_fixture(image_2x3_path: Path) -> None:
    image = cv2.imread(str(image_2x3_path), cv2.IMREAD_COLOR)
    assert image is not None
    image_u8 = cast(NDArray[np.uint8], image)

    detector = PieceDetector(min_area=500)
    result = detector.detect(image_u8)

    assert len(result.bounding_boxes) == 6
    assert len(result.pieces) == 6
    assert result.binary_mask.shape[:2] == image_u8.shape[:2]


def test_detector_finds_4_pieces_in_2x2_fixture(image_2x2_path: Path) -> None:
    image = cv2.imread(str(image_2x2_path), cv2.IMREAD_COLOR)
    assert image is not None
    image_u8 = cast(NDArray[np.uint8], image)

    # This fixture is darker than 2x3; use a lower bright threshold.
    detector = PieceDetector(min_area=500, bright_threshold_low=50)
    result = detector.detect(image_u8)

    assert len(result.bounding_boxes) == 4
    assert len(result.pieces) == 4
    assert result.binary_mask.shape[:2] == image_u8.shape[:2]


def test_detector_finds_6_pieces_in_2x3_replot_norot_fixture(
    image_2x3_replot_norot_bgr: NDArray[np.uint8],
) -> None:
    # Replot fixtures are black pieces on white background; invert for detector.
    detector = PieceDetector(min_area=500)
    result = detector.detect(cv2.bitwise_not(image_2x3_replot_norot_bgr))

    assert len(result.bounding_boxes) == 6
    assert len(result.pieces) == 6
    assert result.binary_mask.shape[:2] == image_2x3_replot_norot_bgr.shape[:2]


def test_detector_bounding_boxes_are_valid(image_2x3_bgr: NDArray[np.uint8]) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    for x, y, w, h in result.bounding_boxes:
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert x + w <= image_2x3_bgr.shape[1]
        assert y + h <= image_2x3_bgr.shape[0]


def test_detector_returns_piece_contours(image_2x3_bgr: NDArray[np.uint8]) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    assert len(result.pieces) == len(result.bounding_boxes)
    for piece, bbox in zip(result.pieces, result.bounding_boxes, strict=True):
        assert piece.bounding_box == bbox
        assert piece.contour.ndim == 3
        assert piece.contour.shape[0] > 0
        assert piece.contour.shape[1] == 1
        assert piece.contour.shape[2] == 2


def test_detector_returns_piece_corners(image_2x3_bgr: NDArray[np.uint8]) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    height, width = image_2x3_bgr.shape[:2]
    for piece in result.pieces:
        assert piece.corners is not None
        corners = piece.corners
        assert corners.shape == (4, 2)
        assert corners.dtype == np.int32
        assert np.all(corners[:, 0] >= 0)
        assert np.all(corners[:, 1] >= 0)
        assert np.all(corners[:, 0] < width)
        assert np.all(corners[:, 1] < height)


def test_detector_finds_12_pieces_in_not_unique_fixture(
    image_not_unique_path: Path,
) -> None:
    image = cv2.imread(str(image_not_unique_path), cv2.IMREAD_COLOR)
    assert image is not None
    image_u8 = cast(NDArray[np.uint8], image)

    detector = PieceDetector(min_area=500)
    result = detector.detect(cv2.bitwise_not(image_u8))

    assert len(result.bounding_boxes) == 12
    assert len(result.pieces) == 12
    assert result.binary_mask.shape[:2] == image_u8.shape[:2]


def test_detector_not_unique_bounding_boxes_are_valid(
    image_not_unique_bgr: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(cv2.bitwise_not(image_not_unique_bgr))

    assert len(result.bounding_boxes) == 12
    assert len(result.pieces) == 12
    for x, y, w, h in result.bounding_boxes:
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert x + w <= image_not_unique_bgr.shape[1]
        assert y + h <= image_not_unique_bgr.shape[0]


def test_detector_generated_square_corners_match_expected_coordinates(
    image_generated_square_gray: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=100)
    result = detector.detect(cv2.bitwise_not(image_generated_square_gray))

    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.corners is not None

    expected_corners = np.array(
        [
            [64, 64],
            [64, 191],
            [191, 191],
            [191, 64],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(piece.corners, expected_corners)


def test_detector_angle_based_corner_detection(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    """Test angle-based corner detection method."""
    detector = PieceDetector(
        min_area=500,
        corner_method="angle",
        corner_kwargs={"k": 5, "angle_threshold": 60.0},
    )
    result = detector.detect(image_2x3_bgr)

    assert len(result.pieces) == 6
    for piece in result.pieces:
        assert piece.corners is not None
        assert piece.corners.shape == (4, 2)
        assert piece.corners.dtype == np.int32


def test_detector_angle_based_with_smoothing(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    """Test angle-based corner detection with contour smoothing."""
    detector = PieceDetector(
        min_area=500,
        corner_method="angle",
        corner_kwargs={"k": 5, "angle_threshold": 60.0, "smooth_window": 3},
    )
    result = detector.detect(image_2x3_bgr)

    assert len(result.pieces) == 6
    for piece in result.pieces:
        assert piece.corners is not None
        assert piece.corners.shape == (4, 2)


def test_detector_approx_poly_corner_detection(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    """Test polygon approximation corner detection method."""
    detector = PieceDetector(
        min_area=500,
        corner_method="approx",
        corner_kwargs={"eps_ratio": 0.02},
    )
    result = detector.detect(image_2x3_bgr)

    assert len(result.pieces) == 6
    for piece in result.pieces:
        assert piece.corners is not None
        assert piece.corners.shape == (4, 2)
        assert piece.corners.dtype == np.int32


def test_detector_approx_poly_with_different_epsilon(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    """Test polygon approximation with different epsilon values."""
    for eps_ratio in [0.01, 0.02, 0.05]:
        detector = PieceDetector(
            min_area=500,
            corner_method="approx",
            corner_kwargs={"eps_ratio": eps_ratio},
        )
        result = detector.detect(image_2x3_bgr)
        assert len(result.pieces) == 6


def test_corner_methods_return_same_count(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    """Verify all corner detection methods return 4 corners per piece."""
    methods = [
        ("angle", {"k": 5, "angle_threshold": 60.0}),
        ("approx", {"eps_ratio": 0.02}),
    ]

    results = []
    for method, kwargs in methods:
        detector = PieceDetector(
            min_area=500,
            corner_method=method,
            corner_kwargs=kwargs,
        )
        result = detector.detect(image_2x3_bgr)
        results.append((method, result))

    # All methods should detect 6 pieces with 4 corners each
    for method, result in results:
        assert len(result.pieces) == 6, f"Method {method} detected wrong piece count"
        for piece in result.pieces:
            assert piece.corners is not None
            assert piece.corners.shape == (
                4,
                2,
            ), f"Method {method} returned wrong corner shape"


def test_detected_corners_follow_contour_point_order(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    assert len(result.pieces) == 6

    for piece in result.pieces:
        assert piece.corners is not None
        contour_pts = piece.contour.reshape(-1, 2).astype(np.float32)
        corner_pts = piece.corners.astype(np.float32)

        corner_indices: list[int] = []
        for corner in corner_pts:
            distances = np.linalg.norm(contour_pts - corner, axis=1)
            corner_indices.append(int(np.argmin(distances)))

        n = len(contour_pts)

        ascending = [corner_indices[0]]
        for idx in corner_indices[1:]:
            value = idx
            while value <= ascending[-1]:
                value += n
            ascending.append(value)
        asc_ok = bool(np.all(np.diff(ascending) > 0))

        descending = [corner_indices[0]]
        for idx in corner_indices[1:]:
            value = idx
            while value >= descending[-1]:
                value -= n
            descending.append(value)
        desc_ok = bool(np.all(np.diff(descending) < 0))

        assert asc_ok or desc_ok
