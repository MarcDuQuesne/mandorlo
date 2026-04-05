"""Piece feature descriptor extraction."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.types_ import Piece


@dataclass
class PieceDescriptor:
    """Descriptor values extracted from a segmented piece."""

    piece_id: int
    area: float
    perimeter: float
    aspect_ratio: float
    hu_moments: NDArray[np.float64]


class PieceDescriptorExtractor:
    """Extract basic shape descriptors from segmented pieces."""

    def describe_piece(self, piece: Piece) -> PieceDescriptor:
        """Compute geometric descriptors from one piece contour."""
        contour = piece.contour.astype(np.int32)

        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))

        x, y, w, h = piece.bounding_box
        _ = (x, y)
        aspect_ratio = float(w) / float(h) if h > 0 else 0.0

        moments = cv2.moments(contour)
        hu = cv2.HuMoments(moments).flatten().astype(np.float64)

        return PieceDescriptor(
            piece_id=piece.id,
            area=area,
            perimeter=perimeter,
            aspect_ratio=aspect_ratio,
            hu_moments=hu,
        )

    def describe_pieces(self, pieces: list[Piece]) -> list[PieceDescriptor]:
        """Compute descriptors for all segmented pieces."""
        return [self.describe_piece(piece) for piece in pieces]
