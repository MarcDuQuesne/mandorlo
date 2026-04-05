"""Pytest configuration and shared fixtures."""

from pathlib import Path

import cv2
import pytest


@pytest.fixture
def image_2x3_path() -> Path:
    """Path to the simple 2x3 fixture image with 6 visible pieces."""
    return Path(__file__).resolve().parent / "2x3.png"


@pytest.fixture
def image_2x3_bgr(image_2x3_path: Path):
    """Load the 2x3 fixture as a BGR image (OpenCV default)."""
    image = cv2.imread(str(image_2x3_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Fixture not found or unreadable: {image_2x3_path}")
    return image


@pytest.fixture
def simple_10_piece_puzzle() -> dict:
    """Fixture: A simple 10-piece synthetic puzzle.
    
    Returns:
        dict: Dictionary with image, pieces, and ground truth adjacency data.
              (To be implemented with SyntheticPuzzleGen)
    """
    pytest.skip("SyntheticPuzzleGen not implemented yet")


@pytest.fixture
def complex_50_piece_puzzle() -> dict:
    """Fixture: A complex 50-piece synthetic puzzle.
    
    Returns:
        dict: Dictionary with image, pieces, and ground truth adjacency data.
              (To be implemented with SyntheticPuzzleGen)
    """
    pytest.skip("SyntheticPuzzleGen not implemented yet")
