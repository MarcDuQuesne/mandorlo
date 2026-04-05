"""Baseline piece detector for clean high-contrast fixtures."""

from dataclasses import dataclass, field
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.image.preprocessing import to_grayscale
from mandorlo.types_ import Piece


@dataclass
class DetectionResult:
    """Container for piece detection outputs."""

    binary_mask: NDArray[np.uint8]
    bounding_boxes: list[tuple[int, int, int, int]]
    pieces: list[Piece] = field(default_factory=list)


class PieceDetector:
    """Detects piece-like connected components in simple puzzle fixtures."""

    def __init__(self, min_area: int = 200, bright_threshold_low: int = 170) -> None:
        self.min_area = min_area
        self.bright_threshold_low = bright_threshold_low

    @staticmethod
    def _order_corners_clockwise(corners: NDArray[np.int32]) -> NDArray[np.int32]:
        """Order corners as top-left, top-right, bottom-right, bottom-left."""
        pts = corners.astype(np.float32)
        sums = pts.sum(axis=1)
        diffs = np.diff(pts, axis=1).reshape(-1)

        ordered = np.zeros((4, 2), dtype=np.int32)
        ordered[0] = corners[int(np.argmin(sums))]
        ordered[2] = corners[int(np.argmax(sums))]
        ordered[1] = corners[int(np.argmin(diffs))]
        ordered[3] = corners[int(np.argmax(diffs))]
        return ordered

    def _compute_piece_corners(self, contour: NDArray[np.int32]) -> NDArray[np.int32]:
        """Approximate piece corners with a minimum-area bounding rectangle."""
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        corners = np.round(box).astype(np.int32)
        return self._order_corners_clockwise(corners)

    def detect(self, image: NDArray[np.uint8]) -> DetectionResult:
        """Detect piece candidate bounding boxes from input image."""
        gray = to_grayscale(image)

        # For our clear fixture, piece interiors are bright and separated by dark borders.
        lower = np.array(self.bright_threshold_low, dtype=np.uint8)
        upper = np.array(255, dtype=np.uint8)
        binary_mask = cast(NDArray[np.uint8], cv2.inRange(gray, lower, upper))
        count, labels_raw, stats_raw, _ = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )
        labels = cast(NDArray[np.int32], labels_raw)
        stats = cast(NDArray[np.int32], stats_raw)

        image_area = gray.shape[0] * gray.shape[1]
        max_area = int(image_area * 0.5)

        candidates: list[tuple[tuple[int, int, int, int], Piece]] = []
        for label in range(1, count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])

            if area < self.min_area or area > max_area:
                continue

            component = np.zeros(labels.shape, dtype=np.uint8)
            component[labels == label] = 255
            contours, _ = cv2.findContours(
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue

            contour = max(contours, key=cv2.contourArea).astype(np.int32)
            corners = self._compute_piece_corners(contour)
            crop = image[y : y + h, x : x + w].copy()
            piece = Piece(
                id=-1,
                contour=contour,
                image_crop=crop,
                bounding_box=(x, y, w, h),
                corners=corners,
            )
            candidates.append(((x, y, w, h), piece))

        sorted_candidates = sorted(
            candidates, key=lambda item: (item[0][1], item[0][0])
        )
        bboxes: list[tuple[int, int, int, int]] = []
        pieces: list[Piece] = []
        for piece_id, (bbox, piece) in enumerate(sorted_candidates):
            piece.id = piece_id
            bboxes.append(bbox)
            pieces.append(piece)

        return DetectionResult(
            binary_mask=binary_mask,
            bounding_boxes=bboxes,
            pieces=pieces,
        )
