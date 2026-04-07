"""Baseline pairwise matcher for puzzle piece descriptors."""

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.features.descriptor import PieceDescriptor
from mandorlo.features.edge_extractor import EdgeFeatureExtractor  # re-exported
from mandorlo.types_ import EdgeFeatures, EdgeMatch, EdgeType, MatchingResult, Piece


@dataclass
class MatchCandidate:
    """Pairwise match score details for one directed candidate."""

    piece_a_id: int
    piece_b_id: int
    score: float
    shape_score: float
    hu_score: float
    area_ratio: float


@dataclass
class MatchResult:
    """Aggregated matching output."""

    candidates: list[MatchCandidate]
    by_piece: dict[int, list[MatchCandidate]]


class PieceMatcher:
    """Compute deterministic pairwise match rankings from descriptors."""

    def __init__(self, w_shape: float = 0.4, w_hu: float = 0.6, top_k: int = 3) -> None:
        if w_shape < 0 or w_hu < 0:
            raise ValueError("Weights must be non-negative")
        if (w_shape + w_hu) == 0:
            raise ValueError("At least one weight must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be > 0")

        weight_sum = w_shape + w_hu
        self.w_shape = w_shape / weight_sum
        self.w_hu = w_hu / weight_sum
        self.top_k = top_k

    def score_pair(self, a: PieceDescriptor, b: PieceDescriptor) -> MatchCandidate:
        """Score one descriptor pair using shape and Hu similarity."""
        # Scalar shape distance based on relative differences.
        area_ratio = (
            min(a.area, b.area) / max(a.area, b.area)
            if max(a.area, b.area) > 0
            else 0.0
        )
        d_area = 1.0 - area_ratio

        peri_ratio = (
            min(a.perimeter, b.perimeter) / max(a.perimeter, b.perimeter)
            if max(a.perimeter, b.perimeter) > 0
            else 0.0
        )
        d_peri = 1.0 - peri_ratio

        aspect_diff = abs(a.aspect_ratio - b.aspect_ratio)

        d_shape = d_area + d_peri + aspect_diff
        shape_score = 1.0 / (1.0 + d_shape)

        # Hu moments distance in signed log space for stability.
        a_hu = self._hu_log_transform(a.hu_moments)
        b_hu = self._hu_log_transform(b.hu_moments)
        d_hu = float(np.linalg.norm(a_hu - b_hu))
        hu_score = 1.0 / (1.0 + d_hu)

        score = self.w_shape * shape_score + self.w_hu * hu_score

        return MatchCandidate(
            piece_a_id=a.piece_id,
            piece_b_id=b.piece_id,
            score=float(np.clip(score, 0.0, 1.0)),
            shape_score=float(np.clip(shape_score, 0.0, 1.0)),
            hu_score=float(np.clip(hu_score, 0.0, 1.0)),
            area_ratio=float(np.clip(area_ratio, 0.0, 1.0)),
        )

    def match(self, descriptors: list[PieceDescriptor]) -> MatchResult:
        """Compute directional top-k match candidates per piece."""
        sorted_desc = sorted(descriptors, key=lambda d: d.piece_id)
        by_piece: dict[int, list[MatchCandidate]] = {
            d.piece_id: [] for d in sorted_desc
        }
        candidates: list[MatchCandidate] = []

        for i, a in enumerate(sorted_desc):
            for j, b in enumerate(sorted_desc):
                if i == j:
                    continue
                candidate = self.score_pair(a, b)
                by_piece[a.piece_id].append(candidate)
                candidates.append(candidate)

        for piece_id, per_piece in by_piece.items():
            per_piece.sort(key=lambda c: (-c.score, c.piece_b_id))
            by_piece[piece_id] = per_piece[: self.top_k]

        candidates.sort(key=lambda c: (c.piece_a_id, -c.score, c.piece_b_id))
        return MatchResult(candidates=candidates, by_piece=by_piece)

    @staticmethod
    def _hu_log_transform(
        hu: NDArray[np.float64], eps: float = 1e-12
    ) -> NDArray[np.float64]:
        hu_arr = np.asarray(hu, dtype=np.float64)
        transformed = np.sign(hu_arr) * np.log10(np.maximum(np.abs(hu_arr), eps))
        return cast(NDArray[np.float64], transformed)


# ============================================================================
# Edge-Level Feature Extraction and Matching
# ============================================================================

# EdgeFeatureExtractor lives in mandorlo.features.edge_extractor and is
# re-exported here for backward compatibility.
__all__ = ["EdgeFeatureExtractor"]


class PairwiseEdgeMatcher:
    """Scores compatibility between two puzzle piece edges.

    Uses curvature profiles to detect complementary edge pairs.
    """

    def __init__(
        self,
        length_tolerance: float = 0.15,
        w_curvature: float = 0.7,
        w_roughness: float = 0.3,
    ) -> None:
        """Initialize edge matcher.

        Args:
            length_tolerance: Maximum relative length difference (0.15 = ±15%).
            w_curvature: Weight for curvature similarity (0 to 1).
            w_roughness: Weight for roughness match (0 to 1).
        """
        if not (0 <= w_curvature <= 1 and 0 <= w_roughness <= 1):
            raise ValueError("Weights must be in [0, 1]")
        weight_sum = w_curvature + w_roughness
        if weight_sum == 0:
            raise ValueError("At least one weight must be positive")

        self.length_tolerance = length_tolerance
        self.w_curvature = w_curvature / weight_sum
        self.w_roughness = w_roughness / weight_sum

    def compute_compatibility(
        self, edge_a: EdgeFeatures, edge_b: EdgeFeatures
    ) -> float:
        """Score compatibility between two edges (0 to 1, higher=better).

        Algorithm:
        1. Check length compatibility (hard constraint)
        2. Flip curvature of edge_b (edges are complementary)
        3. Compare curvature profiles via cross-correlation
        4. Penalize roughness mismatch
        5. Return weighted score

        Args:
            edge_a: Features from first edge.
            edge_b: Features from second edge.

        Returns:
            Compatibility score in [0, 1].
        """
        # 0. Edge-type compatibility (hard constraints).
        # Flat edges never match; two edges of the same type never match.
        # Only an INWARD/OUTWARD pair (blank meets tab) can be compatible.
        if (
            edge_a.edge_type == EdgeType.FLAT
            or edge_b.edge_type == EdgeType.FLAT
            or edge_a.edge_type == edge_b.edge_type
        ):
            return 0.0

        # 1. Length compatibility
        length_ratio = min(edge_a.length, edge_b.length) / max(
            edge_a.length, edge_b.length, 1e-6
        )
        if length_ratio < (1 - self.length_tolerance):
            return 0.0

        # 2. Contour Length compatibility
        length_ratio_contour = min(
            len(edge_a.contour_points), len(edge_b.contour_points)
        ) / max(len(edge_a.contour_points), len(edge_b.contour_points), 1e-6)
        if length_ratio_contour < (1 - self.length_tolerance):
            return 0.0

        # 2. & 3. Curvature profile comparison
        # Flip edge_b because edges are complementary
        curve_a = edge_a.curvature_profile
        curve_b_flipped = -edge_b.curvature_profile

        # Cross-correlation: similarity measure
        # Higher correlation = better match
        correlation = float(np.mean(curve_a * curve_b_flipped))
        curvature_score = max(0.0, correlation)

        # 4. Roughness match (edges should have similar complexity)
        roughness_a = edge_a.curvature_roughness
        roughness_b = edge_b.curvature_roughness
        roughness_diff = abs(roughness_a - roughness_b) / max(
            roughness_a, roughness_b, 0.1
        )
        roughness_score = 1.0 - np.clip(roughness_diff, 0.0, 1.0)

        # 5. Combine signals
        compatibility = (
            # self.w_curvature * curvature_score + self.w_roughness *
            roughness_score
            * length_ratio_contour
            * length_ratio
        )

        return float(np.clip(compatibility, 0.0, 1.0))

    def match_all_edges(
        self,
        pieces: list[Piece],
        edge_features_list: list[dict[str, EdgeFeatures]],
        threshold: float = 0.6,
    ) -> MatchingResult:
        """Find all compatible edge pairs across all pieces.

        Args:
            pieces: List of Piece objects.
            edge_features_list: List of edge feature dicts (parallel to pieces).
            threshold: Minimum confidence to report a match [0, 1].

        Returns:
            MatchingResult with all detected edge matches.

        Raises:
            ValueError: If threshold not in [0, 1] or inputs mismatched.
        """
        if not (0 <= threshold <= 1):
            raise ValueError("threshold must be in [0, 1]")
        if len(pieces) != len(edge_features_list):
            raise ValueError("pieces and edge_features_list must have same length")

        matches: list[EdgeMatch] = []
        edge_features_dict: dict[tuple[int, str], EdgeFeatures] = {}

        # Store all edge features
        for i, piece in enumerate(pieces):
            for edge_name, edge_feat in edge_features_list[i].items():
                key = (piece.id, edge_name)
                edge_features_dict[key] = edge_feat

        # Compare all pairs of pieces
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                piece_a = pieces[i]
                piece_b = pieces[j]
                edges_a = edge_features_list[i]
                edges_b = edge_features_list[j]

                # Compare all 4x4 edge pairs
                for edge_a_name, edge_a_feat in edges_a.items():
                    for edge_b_name, edge_b_feat in edges_b.items():
                        score = self.compute_compatibility(edge_a_feat, edge_b_feat)

                        if score >= threshold:
                            match = EdgeMatch(
                                piece_a_id=piece_a.id,
                                piece_b_id=piece_b.id,
                                edge_a=edge_a_name,
                                edge_b=edge_b_name,
                                confidence=score,
                                details={
                                    "length_a": edge_a_feat.length,
                                    "length_b": edge_b_feat.length,
                                    "roughness_a": edge_a_feat.curvature_roughness,
                                    "roughness_b": edge_b_feat.curvature_roughness,
                                },
                            )
                            matches.append(match)

        # Sort by confidence (descending)
        matches.sort(key=lambda m: m.confidence, reverse=True)

        return MatchingResult(
            matches=matches,
            edge_features=edge_features_dict,
            metadata={
                "threshold": threshold,
                "n_pieces": len(pieces),
                "n_comparisons": len(pieces) * (len(pieces) - 1) // 2 * 16,
            },
        )
