"""Pytest configuration and shared fixtures."""

from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray


@pytest.fixture
def image_2x3_path() -> Path:
    """Path to the simple 2x3 fixture image with 6 visible pieces."""
    return Path(__file__).resolve().parent / "images" / "2x3.png"


@pytest.fixture
def image_2x3_replot_norot_path() -> Path:
    """Path to the 2x3 replot fixture generated without random rotations."""
    return Path(__file__).resolve().parent / "images" / "2x3_replot_norot.png"


@pytest.fixture
def image_2x3_replot_norot_bgr(
    image_2x3_replot_norot_path: Path,
) -> NDArray[np.uint8]:
    """Load the 2x3 no-rotation replot fixture as a BGR image."""
    image = cv2.imread(str(image_2x3_replot_norot_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Fixture not found or unreadable: {image_2x3_replot_norot_path}"
        )
    return cast(NDArray[np.uint8], image)


@pytest.fixture
def image_2x2_path() -> Path:
    """Path to the simple 2x2 fixture image with 4 visible pieces."""
    return Path(__file__).resolve().parent / "images" / "2x2.png"


@pytest.fixture
def image_2x2_bgr(image_2x2_path: Path) -> NDArray[np.uint8]:
    """Load the 2x2 fixture as a BGR image (OpenCV default)."""
    image = cv2.imread(str(image_2x2_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Fixture not found or unreadable: {image_2x2_path}")
    return cast(NDArray[np.uint8], image)


@pytest.fixture
def image_2x3_bgr(image_2x3_path: Path) -> NDArray[np.uint8]:
    """Load the 2x3 fixture as a BGR image (OpenCV default)."""
    image = cv2.imread(str(image_2x3_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Fixture not found or unreadable: {image_2x3_path}")
    return cast(NDArray[np.uint8], image)


@pytest.fixture
def image_not_unique_path() -> Path:
    """Path to the not-unique fixture image with 12 visible pieces."""
    return Path(__file__).resolve().parent / "images" / "not-unique.jpg"


@pytest.fixture
def image_not_unique_bgr(image_not_unique_path: Path) -> NDArray[np.uint8]:
    """Load the not-unique fixture as a BGR image (OpenCV default)."""
    image = cv2.imread(str(image_not_unique_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Fixture not found or unreadable: {image_not_unique_path}"
        )
    return cast(NDArray[np.uint8], image)


@pytest.fixture
def image_generated_square_path() -> Path:
    """Path to generated square outline fixture image."""
    return (
        Path(__file__).resolve().parent
        / "images"
        / "generated_black_square_on_white.png"
    )


@pytest.fixture
def image_generated_square_gray(image_generated_square_path: Path) -> NDArray[np.uint8]:
    """Load the generated square fixture as a grayscale image."""
    image = cv2.imread(str(image_generated_square_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(
            f"Fixture not found or unreadable: {image_generated_square_path}"
        )
    return cast(NDArray[np.uint8], image)


@pytest.fixture
def image_3_keys_1_hole_path() -> Path:
    """Path to the 3-keys-1-hole fixture image."""
    return Path(__file__).resolve().parent / "images" / "3_keys_1_hole.png"


@pytest.fixture
def image_3_keys_1_hole_bgr(image_3_keys_1_hole_path: Path) -> NDArray[np.uint8]:
    """Load the 3-keys-1-hole fixture as a BGR image (OpenCV default)."""
    image = cv2.imread(str(image_3_keys_1_hole_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Fixture not found or unreadable: {image_3_keys_1_hole_path}"
        )
    return cast(NDArray[np.uint8], image)


@pytest.fixture
def simple_10_piece_puzzle() -> dict[str, object]:
    """Fixture: A simple 10-piece synthetic puzzle.

    Returns:
        dict: Dictionary with image, pieces, and ground truth adjacency data.
                (To be implemented with SyntheticPuzzleGen)
    """
    pytest.skip("SyntheticPuzzleGen not implemented yet")


@pytest.fixture
def complex_50_piece_puzzle() -> dict[str, object]:
    """Fixture: A complex 50-piece synthetic puzzle.

    Returns:
        dict: Dictionary with image, pieces, and ground truth adjacency data.
                (To be implemented with SyntheticPuzzleGen)
    """
    pytest.skip("SyntheticPuzzleGen not implemented yet")
