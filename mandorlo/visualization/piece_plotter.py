"""Visualization helpers for plotting detected puzzle pieces."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import DetectionResult


class PiecePlotter:
    """Renders piece detection overlays for notebook and debugging usage."""

    def render_detection(
        self,
        image: NDArray[np.uint8],
        detection: DetectionResult,
        *,
        fill_alpha: float = 0.35,
        show_contours: bool = True,
        show_corners: bool = True,
        show_corner_indices: bool = True,
        show_bounding_boxes: bool = True,
    ) -> NDArray[np.uint8]:
        """Render a visualization overlay for detected pieces.

        Returns an RGB image suitable for matplotlib.
        """
        if fill_alpha < 0.0 or fill_alpha > 1.0:
            raise ValueError("fill_alpha must be in [0.0, 1.0]")

        canvas = self._to_rgb(image)
        fill_overlay = canvas.copy()

        cmap = plt.get_cmap("tab20", max(len(detection.pieces), 1))

        for idx, piece in enumerate(detection.pieces):
            r, g, b, _ = cmap(idx)
            color_rgb = (int(r * 255), int(g * 255), int(b * 255))

            if fill_alpha > 0.0:
                cv2.drawContours(
                    fill_overlay,
                    [piece.contour],
                    -1,
                    color_rgb,
                    thickness=cv2.FILLED,
                )

            if show_contours:
                cv2.drawContours(canvas, [piece.contour], -1, color_rgb, 3)

            if show_corners and piece.corners is not None:
                for corner_idx, (cx, cy) in enumerate(piece.corners):
                    cv2.circle(canvas, (int(cx), int(cy)), 5, (255, 255, 255), -1)
                    cv2.circle(canvas, (int(cx), int(cy)), 2, color_rgb, -1)
                    if show_corner_indices:
                        cv2.putText(
                            canvas,
                            str(corner_idx),
                            (int(cx) + 4, int(cy) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            color_rgb,
                            1,
                            cv2.LINE_AA,
                        )

        if fill_alpha > 0.0:
            canvas = cv2.addWeighted(
                fill_overlay, fill_alpha, canvas, 1 - fill_alpha, 0
            )

        if show_bounding_boxes:
            for x, y, w, h in detection.bounding_boxes:
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 0, 0), 2)

        return canvas

    @staticmethod
    def _to_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Convert grayscale/BGR inputs to RGB."""
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raise ValueError("Expected 2D grayscale or 3-channel image")
