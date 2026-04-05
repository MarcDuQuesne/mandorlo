"""Core data types and structures."""

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
from numpy.typing import NDArray


@dataclass
class Piece:
    """Represents a single puzzle piece."""

    id: int
    contour: NDArray[np.int32]
    image_crop: NDArray[np.uint8]
    edge_descriptors: Dict[str, NDArray[np.float32]] = field(default_factory=dict)
    bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    corners: NDArray[np.int32] | None = None  # shape (4, 2), clockwise from top-left
    rotation_deg: float = 0.0

    def __repr__(self) -> str:
        """String representation of piece."""
        return f"Piece(id={self.id}, contour_points={len(self.contour)})"


@dataclass
class EdgeMatch:
    """Represents a match between two piece edges."""

    piece_a_id: int
    piece_b_id: int
    edge_a: str  # 'top', 'bottom', 'left', 'right'
    edge_b: str
    confidence: float

    def __repr__(self) -> str:
        """String representation of edge match."""
        return (
            f"EdgeMatch(piece_{self.piece_a_id}."
            f"{self.edge_a} <-> piece_{self.piece_b_id}."
            f"{self.edge_b}, confidence={self.confidence:.3f})"
        )


@dataclass
class Placement:
    """Represents the position and orientation of a piece in the solved puzzle."""

    piece_id: int
    x: float
    y: float
    rotation_deg: float  # 0, 90, 180, 270

    def __repr__(self) -> str:
        """String representation of placement."""
        return (
            f"Placement(piece={self.piece_id}, "
            f"pos=({self.x:.1f}, {self.y:.1f}), "
            f"rot={self.rotation_deg}°)"
        )


@dataclass
class SolvedPuzzle:
    """Represents a fully assembled and solved puzzle."""

    pieces: Dict[int, Piece]
    placements: Dict[int, Placement]
    edge_matches: List[EdgeMatch] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        """String representation of solved puzzle."""
        return (
            f"SolvedPuzzle(pieces={len(self.pieces)}, "
            f"matches={len(self.edge_matches)})"
        )
