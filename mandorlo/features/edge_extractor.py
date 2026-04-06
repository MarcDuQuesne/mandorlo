"""Edge feature extraction from puzzle piece contours."""

import numpy as np
from numpy.typing import NDArray

from mandorlo.types_ import EdgeFeatures, EdgeType, Piece


class EdgeFeatureExtractor:
    """Extracts curvature and geometric features from puzzle piece edges."""

    def __init__(self, n_samples: int = 50, flat_threshold: float = 0.05) -> None:
        """Initialize edge feature extractor.

        Args:
            n_samples: Number of samples for curvature profile (default 50).
            flat_threshold: Fraction of edge length used as the dead-band for
                flat classification.  Edges whose mean perpendicular deviation
                from the chord is below ``flat_threshold * chord_length`` are
                labelled FLAT (default 0.05 = 5 %).
        """
        self.n_samples = n_samples
        self.flat_threshold = flat_threshold

    def extract_edge(
        self,
        piece: Piece,
        edge_name: str,
    ) -> EdgeFeatures:
        """Extract features from one edge of a piece.

        Args:
            piece: The Piece object with contour and corners.
            edge_name: Edge identifier ('top', 'right', 'bottom', 'left').

        Returns:
            EdgeFeatures with curvature profile, length, and geometry.

        Raises:
            ValueError: If edge_name is invalid or piece has no corners.
        """
        if edge_name not in ["top", "right", "bottom", "left"]:
            raise ValueError(f"Invalid edge_name: {edge_name}")
        if piece.corners is None:
            raise ValueError("Piece must have corner points set")

        # Map edge name to corner indices (corners ordered: TL, TR, BR, BL)
        corner_map = {
            "top": (0, 1),  # top-left to top-right
            "right": (1, 2),  # top-right to bottom-right
            "bottom": (2, 3),  # bottom-right to bottom-left
            "left": (3, 0),  # bottom-left to top-left
        }
        start_idx, end_idx = corner_map[edge_name]
        start_corner = piece.corners[start_idx]
        end_corner = piece.corners[end_idx]

        # Extract contour segment for this edge
        edge_contour = self._extract_contour_segment(
            piece.contour, start_corner, end_corner
        )

        # Compute edge features
        edge_length = float(
            np.linalg.norm(
                end_corner.astype(np.float32) - start_corner.astype(np.float32)
            )
        )

        curvature_profile = self._compute_curvature_profile(edge_contour)
        curvature_roughness = float(np.std(curvature_profile))

        edge_type = self._classify_edge_type(
            edge_contour,
            start_corner.astype(np.float32),
            end_corner.astype(np.float32),
        )

        return EdgeFeatures(
            piece_id=piece.id,
            edge_name=edge_name,
            edge_type=edge_type,
            length=edge_length,
            curvature_profile=curvature_profile,
            curvature_roughness=curvature_roughness,
            contour_points=edge_contour,
            start_point=tuple(start_corner.astype(float)),
            end_point=tuple(end_corner.astype(float)),
        )

    def extract_all_edges(self, piece: Piece) -> dict[str, EdgeFeatures]:
        """Extract features for all 4 edges of a piece.

        Args:
            piece: The Piece object.

        Returns:
            Dictionary mapping edge_name -> EdgeFeatures.
        """
        edges = {}
        for edge_name in ["top", "right", "bottom", "left"]:
            edges[edge_name] = self.extract_edge(piece, edge_name)
        return edges

    def _classify_edge_type(
        self,
        edge_contour: NDArray[np.float32],
        start: NDArray[np.float32],
        end: NDArray[np.float32],
    ) -> EdgeType:
        """Classify edge as FLAT, INWARD, or OUTWARD.

        Uses the mean signed perpendicular distance from the contour points to
        the chord (straight line from start to end).  Points on one side of the
        chord indicate a tab (OUTWARD) or a blank (INWARD); points distributed
        around zero indicate a flat border edge.

        Args:
            edge_contour: Contour points for the edge, shape (m, 2).
            start: Edge start corner coordinate.
            end: Edge end corner coordinate.

        Returns:
            EdgeType classification.
        """
        chord = end - start
        chord_len = float(np.linalg.norm(chord))
        if chord_len < 1e-6 or len(edge_contour) < 2:
            return EdgeType.FLAT

        # Unit normal perpendicular to the chord (left-hand side = positive).
        normal = np.array([-chord[1], chord[0]], dtype=np.float32) / chord_len
        signed_dists = (edge_contour - start) @ normal
        mean_dist = float(np.mean(signed_dists))

        dead_band = self.flat_threshold * chord_len
        if mean_dist > dead_band:
            return EdgeType.OUTWARD
        if mean_dist < -dead_band:
            return EdgeType.INWARD
        return EdgeType.FLAT

    @staticmethod
    def _extract_contour_segment(
        contour: NDArray[np.int32],
        start_point: NDArray[np.int32],
        end_point: NDArray[np.int32],
    ) -> NDArray[np.float32]:
        """Extract contour points between two corners.

        Finds the path along the contour from start_point to end_point.
        Assumes contour is a closed loop.

        Args:
            contour: Full contour, shape (n, 2) or (n, 1, 2).
            start_point: Starting corner coordinates.
            end_point: Ending corner coordinates.

        Returns:
            Contour segment as float32 array, shape (m, 2).
        """
        # Reshape contour if needed
        if contour.ndim == 3:
            contour = contour.reshape(-1, 2)

        contour_float = contour.astype(np.float32)

        # Find closest indices to start and end
        start_idx = int(np.argmin(np.linalg.norm(contour_float - start_point, axis=1)))
        end_idx = int(np.argmin(np.linalg.norm(contour_float - end_point, axis=1)))

        # Extract segment (handling wraparound)
        if start_idx <= end_idx:
            segment = contour_float[start_idx : end_idx + 1]
        else:
            segment = np.vstack(
                [contour_float[start_idx:], contour_float[: end_idx + 1]]
            )

        return segment

    def _compute_curvature_profile(
        self, edge_contour: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Compute normalized curvature signature along edge.

        Args:
            edge_contour: Contour points for one edge, shape (m, 2).

        Returns:
            Normalized curvature profile, shape (n_samples,) with values in [-1, 1].
        """
        if len(edge_contour) < 3:
            # Edge too small, return zeros
            return np.zeros(self.n_samples, dtype=np.float32)

        # Resample edge to fixed n_samples
        resampled = self._resample_curve(edge_contour, self.n_samples)

        # Compute curvature at each sample using central differences
        curvatures = []
        for i in range(len(resampled)):
            i_prev = (i - 1) % len(resampled)
            i_next = (i + 1) % len(resampled)

            p_prev = resampled[i_prev]
            p_curr = resampled[i]
            p_next = resampled[i_next]

            # Vectors
            v1 = p_curr - p_prev
            v2 = p_next - p_curr

            # Normalize
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)

            if norm_v1 < 1e-6 or norm_v2 < 1e-6:
                curvatures.append(0.0)
                continue

            v1_norm = v1 / norm_v1
            v2_norm = v2 / norm_v2

            # Signed angle (turn angle)
            cross = v1_norm[0] * v2_norm[1] - v1_norm[1] * v2_norm[0]
            dot = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
            angle = float(np.arctan2(cross, dot))
            curvatures.append(angle)

        # Normalize to [-1, 1]
        curvatures_array = np.array(curvatures, dtype=np.float32)
        max_abs_curv = np.max(np.abs(curvatures_array))
        if max_abs_curv > 1e-6:
            curvatures_array /= max_abs_curv

        return np.clip(curvatures_array, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _resample_curve(
        points: NDArray[np.float32], n_samples: int
    ) -> NDArray[np.float32]:
        """Resample curve to fixed number of points using arc length.

        Args:
            points: Curve points, shape (m, 2).
            n_samples: Target number of samples.

        Returns:
            Resampled points, shape (n_samples, 2).
        """
        if len(points) <= 1:
            return points

        # Compute arc lengths
        diffs = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        arc_lengths = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        total_length = arc_lengths[-1]

        if total_length < 1e-6:
            return points

        # Target sampling positions
        target_positions = np.linspace(0, total_length, n_samples)

        # Interpolate using arc length
        resampled = np.interp(target_positions, arc_lengths, points[:, 0]).reshape(
            -1, 1
        )
        resampled = np.hstack(
            [
                resampled,
                np.interp(target_positions, arc_lengths, points[:, 1]).reshape(-1, 1),
            ]
        )

        return resampled.astype(np.float32)
