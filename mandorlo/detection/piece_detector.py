"""Baseline piece detector for clean high-contrast fixtures."""

from dataclasses import dataclass, field
from typing import Any, cast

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

    def __init__(
        self,
        min_area: int = 200,
        bright_threshold_low: int = 170,
        corner_method: str = "approx",
        corner_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.min_area = min_area
        self.bright_threshold_low = bright_threshold_low
        self.corner_method = corner_method
        self.corner_kwargs = corner_kwargs or {}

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
        """Compute piece corners using the configured method.

        Supported methods:
        - "angle": Angle-based corner detection
        - "approx": Polygon approximation
        """
        if self.corner_method == "angle":
            return self._compute_corners_angle_based(contour, **self.corner_kwargs)
        else:
            return self._compute_corners_approx_poly(contour, **self.corner_kwargs)

    @staticmethod
    def _order_corners_by_contour_index(
        corners: NDArray[np.int32], contour: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """Order corners by nearest contour point index.

        The contour points are assumed to be already ordered along the piece
        boundary. Each corner is matched to its nearest contour point, and
        corners are sorted by those indices.
        """
        contour_pts = contour.reshape(-1, 2).astype(np.float32)
        corner_pts = corners.astype(np.int32)

        matched: list[tuple[int, int]] = []
        used_contour_indices: set[int] = set()

        for corner_idx, corner in enumerate(corner_pts.astype(np.float32)):
            distances = np.linalg.norm(contour_pts - corner, axis=1)
            sorted_indices = np.argsort(distances)

            selected = None
            for contour_idx in sorted_indices:
                contour_idx_int = int(contour_idx)
                if contour_idx_int not in used_contour_indices:
                    selected = contour_idx_int
                    break

            if selected is None:
                selected = int(sorted_indices[0])

            used_contour_indices.add(selected)
            matched.append((corner_idx, selected))

        ordered_corner_indices = [
            corner_idx for corner_idx, _ in sorted(matched, key=lambda item: item[1])
        ]
        ordered = corner_pts[np.array(ordered_corner_indices, dtype=np.int32)]

        return ordered

    def _compute_corners_angle_based(
        self,
        contour: NDArray[np.int32],
        k: int = 5,
        angle_threshold: float = 60.0,
        smooth_window: int = 0,
    ) -> NDArray[np.int32]:
        """Detect corners using angle-based method.

        Computes vectors between points separated by k steps along the contour.
        A corner is detected where the angle between vectors is sharp (< angle_threshold).
        Applies non-maximum suppression to avoid multiple detections per corner.

        Args:
            contour: Contour points of shape (N, 1, 2)
            k: Neighborhood size for vector computation
            angle_threshold: Maximum angle in degrees to be considered a corner
            smooth_window: Window size for contour smoothing (0 = no smoothing)

        Returns:
            Array of 4 corner points ordered clockwise
        """
        contour_pts = contour.reshape(-1, 2).astype(np.float32)
        n = len(contour_pts)

        if n < 2 * k + 1:
            # Fallback if contour is too small
            return self._compute_corners_approx_poly(contour)

        # Apply smoothing if requested
        if smooth_window > 1:
            kernel = np.ones(smooth_window) / smooth_window
            for dim in range(2):
                contour_pts[:, dim] = np.convolve(
                    contour_pts[:, dim], kernel, mode="same"
                )

        corner_candidates: list[tuple[int, float]] = []

        for i in range(n):
            # Indices with wrapping
            prev_idx = (i - k) % n
            next_idx = (i + k) % n

            # Vectors from current point to neighbors
            v1 = contour_pts[prev_idx] - contour_pts[i]
            v2 = contour_pts[next_idx] - contour_pts[i]

            # Normalize vectors
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)

            if norm_v1 < 1e-6 or norm_v2 < 1e-6:
                continue

            v1_norm = v1 / norm_v1
            v2_norm = v2 / norm_v2

            # Angle between vectors using dot product
            cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
            angle_rad = np.arccos(cos_angle)
            angle_deg = float(np.degrees(angle_rad))

            # Corner if angle is sharp (< threshold)
            if angle_deg > angle_threshold:
                # Quality score: higher for sharper corners
                quality = 1.0 - (angle_deg / angle_threshold)
                corner_candidates.append((i, quality))

        if not corner_candidates:
            return self._compute_corners_approx_poly(contour)

        # Apply non-maximum suppression
        retained_indices = self._nms_corners(corner_candidates, contour_pts)

        if len(retained_indices) < 3:
            return self._compute_corners_approx_poly(contour)

        # If we have more than 4, keep the best 4
        if len(retained_indices) > 4:
            best_corners = sorted(
                [
                    (idx, score)
                    for idx, score in corner_candidates
                    if idx in retained_indices
                ],
                key=lambda x: x[1],
                reverse=True,
            )[:4]
            retained_indices = sorted([idx for idx, _ in best_corners])

        corners = contour_pts[retained_indices].astype(np.int32)
        return self._order_corners_clockwise(corners)

    def _compute_corners_approx_poly(
        self, contour: NDArray[np.int32], eps_ratio: float = 0.02
    ) -> NDArray[np.int32]:
        """Detect corners using polygon approximation.

        Simplifies the contour using Douglas-Peucker algorithm.

        Args:
            contour: Contour points of shape (N, 1, 2)
            eps_ratio: Approximation accuracy as a fraction of contour perimeter

        Returns:
            Array of 4 corner points ordered clockwise
        """
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, eps_ratio * peri, True)
        corners = approx[:, 0, :].astype(np.float32)

        if len(corners) < 3:
            raise ValueError("Not enough corners detected by approxPolyDP")

        # If we have more than 4 corners, use convex hull to get 4
        if len(corners) > 4:
            hull = cv2.convexHull(corners.astype(np.int32))
            corners = hull[:, 0, :].astype(np.float32)

        if len(corners) < 4:
            raise ValueError("Not enough corners detected by approxPolyDP")

        return self._order_corners_clockwise(corners.astype(np.int32))

    @staticmethod
    def _nms_corners(
        corner_candidates: list[tuple[int, float]], contour_pts: NDArray[np.float32]
    ) -> list[int]:
        """Apply non-maximum suppression to corner candidates.

        Args:
            corner_candidates: List of (point_index, quality_score)
            contour_pts: The contour points for distance calculation

        Returns:
            List of point indices of retained corners
        """
        if not corner_candidates:
            return []

        # Sort by score (descending)
        sorted_candidates = sorted(corner_candidates, key=lambda x: x[1], reverse=True)
        retained: list[int] = []
        min_distance = 10

        for idx, _score in sorted_candidates:
            # Check if this corner is far enough from retained corners
            is_far_enough = True
            for retained_idx in retained:
                dist = float(
                    np.linalg.norm(contour_pts[idx] - contour_pts[retained_idx])
                )
                if dist < min_distance:
                    is_far_enough = False
                    break

            if is_far_enough:
                retained.append(idx)

        return sorted(retained)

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
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if not contours:
                continue

            contour = max(contours, key=cv2.contourArea).astype(np.int32)
            corners = self._compute_piece_corners(contour)
            corners = self._order_corners_by_contour_index(corners, contour)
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
