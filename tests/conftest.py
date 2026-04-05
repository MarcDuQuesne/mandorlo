"""Pytest configuration and shared fixtures."""

import pytest


@pytest.fixture
def simple_10_piece_puzzle() -> dict:
    """Fixture: A simple 10-piece synthetic puzzle.
    
    Returns:
        dict: Dictionary with image, pieces, and ground truth adjacency data.
              (To be implemented with SyntheticPuzzleGen)
    """
    # TODO: Implement once SyntheticPuzzleGen is ready
    pass


@pytest.fixture
def complex_50_piece_puzzle() -> dict:
    """Fixture: A complex 50-piece synthetic puzzle.
    
    Returns:
        dict: Dictionary with image, pieces, and ground truth adjacency data.
              (To be implemented with SyntheticPuzzleGen)
    """
    # TODO: Implement once SyntheticPuzzleGen is ready
    pass
