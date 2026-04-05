"""Baseline piece segmentation for clean test fixtures."""

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.types_ import Piece


@dataclass
class SegmentationResult:
    """Container for segmentation outputs."""

    binary_mask: NDArray[np.uint8]
    pieces: list[Piece]


class PieceSegmenter:
    """Segments puzzle pieces from a high-contrast image."""

    def __init__(
        self,
        threshold: int = 245,
        min_area: int = 200,
        bright_threshold_low: int = 170,
    ) -> None:
        self.threshold = threshold
        self.min_area = min_area
        self.bright_threshold_low = bright_threshold_low

    def segment(self, image: NDArray[np.uint8]) -> SegmentationResult:
        """Segment pieces from an RGB/BGR image.

        This baseline implementation is intentionally simple and tuned for clear
        black/gray-on-white fixtures.
        """
        if image.ndim not in (2, 3):
            raise ValueError("Expected 2D grayscale or 3D color image")

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_u8 = cast(NDArray[np.uint8], gray)
        # Strategy 1: foreground extraction from dark pixels.
        _, binary_mask_raw = cv2.threshold(
            gray_u8, self.threshold, 255, cv2.THRESH_BINARY_INV
        )
        binary_mask = cast(NDArray[np.uint8], binary_mask_raw)
        count, labels_raw, stats_raw, _ = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )
        labels = cast(NDArray[np.int32], labels_raw)
        stats = cast(NDArray[np.int32], stats_raw)
        pieces = self._extract_pieces(image=image, labels=labels, stats=stats)

        # Strategy 2 fallback: detect bright piece interiors separated by dark borders.
        if len(pieces) <= 1:
            lower = np.array(self.bright_threshold_low, dtype=np.uint8)
            upper = np.array(255, dtype=np.uint8)
            bright_mask = cast(NDArray[np.uint8], cv2.inRange(gray_u8, lower, upper))
            (
                bright_count,
                bright_labels_raw,
                bright_stats_raw,
                _,
            ) = cv2.connectedComponentsWithStats(
                bright_mask,
                connectivity=8,
            )
            bright_labels = cast(NDArray[np.int32], bright_labels_raw)
            bright_stats = cast(NDArray[np.int32], bright_stats_raw)

            image_area = gray_u8.shape[0] * gray_u8.shape[1]
            pieces = self._extract_pieces(
                image=image,
                labels=bright_labels,
                stats=bright_stats,
                max_area=max(self.min_area, int(image_area * 0.5)),
            )

        return SegmentationResult(binary_mask=binary_mask, pieces=pieces)

    def _extract_pieces(
        self,
        image: NDArray[np.uint8],
        labels: NDArray[np.int32],
        stats: NDArray[np.int32],
        max_area: int | None = None,
    ) -> list[Piece]:
        pieces: list[Piece] = []
        piece_id = 0
        count = int(stats.shape[0])

        for label in range(1, count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])

            if area < self.min_area:
                continue
            if max_area is not None and area > max_area:
                continue

            component = np.zeros(labels.shape, dtype=np.uint8)
            component[labels == label] = 255

            contours, _ = cv2.findContours(
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue

            contour = max(contours, key=cv2.contourArea).astype(np.int32)
            crop = image[y : y + h, x : x + w].copy()

            pieces.append(
                Piece(
                    id=piece_id,
                    contour=contour,
                    image_crop=crop,
                    bounding_box=(x, y, w, h),
                )
            )
            piece_id += 1

        return pieces
