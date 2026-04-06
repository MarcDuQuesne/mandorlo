"""Core data types and structures."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

import numpy as np
from numpy.typing import NDArray


class EdgeType(Enum):
    """Shape classification of a puzzle piece edge."""

    FLAT = "flat"
    """Border edge — straight, no protrusion or recess."""

    INWARD = "inward"
    """Blank / hole — edge curves inward away from the piece."""

    OUTWARD = "outward"
    """Tab / key — edge curves outward toward the neighbouring piece."""


@dataclass
class EdgeFeatures:
    """Extracted features from a single piece edge."""

    piece_id: int
    edge_name: str  # 'top', 'bottom', 'left', 'right'
    edge_type: EdgeType
    """Whether the edge is flat (border), inward (blank/hole), or outward (tab/key)."""

    length: float
    """Euclidean distance between edge endpoints."""

    curvature_profile: NDArray[np.float32]
    """Normalized curvature signature, shape (n_samples,), values in [-1, 1].
    Encodes how much the edge deviates from a straight line at each point.
    """

    curvature_roughness: float
    """Standard deviation of curvature profile. Measures edge complexity.
    Smooth edges have low roughness, jagged edges have high roughness.
    """

    contour_points: NDArray[np.float32]
    """Contour coordinates for this edge, shape (m, 2) where m >= n_samples."""

    start_point: tuple[float, float]
    """Pixel coordinate of edge start (corner)."""

    end_point: tuple[float, float]
    """Pixel coordinate of edge end (corner)."""

    def __repr__(self) -> str:
        """String representation of edge features."""
        return (
            f"EdgeFeatures(piece={self.piece_id}, {self.edge_name}, "
            f"len={self.length:.1f}, roughness={self.curvature_roughness:.3f})"
        )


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
    """Represents a detected match between two piece edges.

    Indicates that edge_a of piece_a is compatible with edge_b of piece_b,
    with a confidence score reflecting match quality.
    """

    piece_a_id: int
    """First piece ID."""

    piece_b_id: int
    """Second piece ID."""

    edge_a: str
    """Edge name of piece_a: 'top', 'bottom', 'left', 'right'."""

    edge_b: str
    """Edge name of piece_b: 'top', 'bottom', 'left', 'right'."""

    confidence: float
    """Match confidence score in [0, 1]. Higher = better match."""

    details: Dict[str, float] = field(default_factory=dict)
    """Optional detailed scoring breakdown (length_match, curvature_score, etc)."""

    def __repr__(self) -> str:
        """String representation of edge match."""
        return (
            f"EdgeMatch(piece_{self.piece_a_id}."
            f"{self.edge_a} <-> piece_{self.piece_b_id}."
            f"{self.edge_b}, confidence={self.confidence:.3f})"
        )


@dataclass
class MatchingResult:
    """Results from pairwise matching engine."""

    matches: List[EdgeMatch]
    """All detected edge matches, sorted by confidence (descending)."""

    edge_features: Dict[tuple[int, str], EdgeFeatures] = field(default_factory=dict)
    """Extracted edge features, keyed by (piece_id, edge_name)."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Matching parameters and statistics (threshold, n_comparisons, etc)."""

    def __repr__(self) -> str:
        """String representation of matching result."""
        return f"MatchingResult(matches={len(self.matches)} found)"

    @property
    def top_matches(self) -> List[EdgeMatch]:
        """Return matches sorted by confidence (descending)."""
        return sorted(self.matches, key=lambda m: m.confidence, reverse=True)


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
