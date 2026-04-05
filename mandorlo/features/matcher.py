"""Baseline pairwise matcher for puzzle piece descriptors."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from mandorlo.features.descriptor import PieceDescriptor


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
