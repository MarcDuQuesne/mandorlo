"""Baseline piece detector for clean high-contrast fixtures."""

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.image.preprocessing import to_grayscale


@dataclass
class DetectionResult:
    """Container for piece detection outputs."""

    binary_mask: NDArray[np.uint8]
    bounding_boxes: list[tuple[int, int, int, int]]


class PieceDetector:
    """Detects piece-like connected components in simple puzzle fixtures."""

    def __init__(self, min_area: int = 200, bright_threshold_low: int = 170) -> None:
        self.min_area = min_area
        self.bright_threshold_low = bright_threshold_low

    def detect(self, image: NDArray[np.uint8]) -> DetectionResult:
        """Detect piece candidate bounding boxes from input image."""
        gray = to_grayscale(image)

        # For our clear fixture, piece interiors are bright and separated by dark borders.
        lower = np.array(self.bright_threshold_low, dtype=np.uint8)
        upper = np.array(255, dtype=np.uint8)
        binary_mask = cast(NDArray[np.uint8], cv2.inRange(gray, lower, upper))
        count, _, stats_raw, _ = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )
        stats = cast(NDArray[np.int32], stats_raw)

        image_area = gray.shape[0] * gray.shape[1]
        max_area = int(image_area * 0.5)

        bboxes: list[tuple[int, int, int, int]] = []
        for label in range(1, count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])

            if area < self.min_area or area > max_area:
                continue
            bboxes.append((x, y, w, h))

        bboxes.sort(key=lambda box: (box[1], box[0]))
        return DetectionResult(binary_mask=binary_mask, bounding_boxes=bboxes)
