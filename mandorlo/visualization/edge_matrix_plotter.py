"""Visualization helpers for full edge-to-edge compatibility matrices."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

from mandorlo.types_ import MatchingResult, Piece


class EdgeMatrixPlotter:
    """Builds and renders full edge-level compatibility matrices."""

    def build_full_edge_matrix(
        self,
        pieces: Sequence[Piece],
        matching_result: MatchingResult,
        edge_order: Sequence[str] = ("top", "right", "bottom", "left"),
    ) -> tuple[NDArray[np.float32], list[str]]:
        """Build an NxN edge score matrix for all edges across all pieces.

        Args:
            pieces: Detected puzzle pieces.
            matching_result: Pairwise edge matching output.
            edge_order: Stable order of edge names per piece.

        Returns:
            A tuple of:
            - score matrix with shape (n_edges, n_edges)
            - edge labels in the same matrix order, e.g. ``P2:R``
        """
        piece_ids = [piece.id for piece in pieces]
        edge_keys = [
            (piece_id, edge_name) for piece_id in piece_ids for edge_name in edge_order
        ]

        n_edges = len(edge_keys)
        edge_index = {key: idx for idx, key in enumerate(edge_keys)}
        score_matrix = np.zeros((n_edges, n_edges), dtype=np.float32)

        for match in matching_result.matches:
            key_a = (match.piece_a_id, match.edge_a)
            key_b = (match.piece_b_id, match.edge_b)

            if key_a not in edge_index or key_b not in edge_index:
                continue

            i = edge_index[key_a]
            j = edge_index[key_b]
            score_matrix[i, j] = max(score_matrix[i, j], match.confidence)
            score_matrix[j, i] = max(score_matrix[j, i], match.confidence)

        np.fill_diagonal(score_matrix, 0.0)

        edge_labels = [
            f"P{piece_id}:{edge_name[0].upper()}" for piece_id, edge_name in edge_keys
        ]
        return score_matrix, edge_labels

    def plot_full_edge_matrix(
        self,
        score_matrix: NDArray[np.float32],
        edge_labels: Sequence[str],
        *,
        annotate_threshold: float = 0.5,
        figsize: tuple[int, int] = (15, 13),
    ) -> tuple[Figure, Axes]:
        """Render a full edge-to-edge score heatmap.

        Args:
            score_matrix: Edge compatibility matrix.
            edge_labels: Axis labels matching matrix row/column order.
            annotate_threshold: Minimum score required for text annotation.
            figsize: Matplotlib figure size.

        Returns:
            The matplotlib figure and axes used to render the heatmap.
        """
        n_edges = score_matrix.shape[0]
        if score_matrix.shape[0] != score_matrix.shape[1]:
            raise ValueError("score_matrix must be square")
        if len(edge_labels) != n_edges:
            raise ValueError("edge_labels length must match score_matrix dimensions")

        colors = ["#0000FF", "#00FFFF", "#00FF00", "#FFFF00", "#FF0000"]
        cmap = LinearSegmentedColormap.from_list("blue_red", colors, N=256)

        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(score_matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1)

        ax.set_xticks(np.arange(n_edges))
        ax.set_yticks(np.arange(n_edges))
        ax.set_xticklabels(edge_labels, fontsize=8)
        ax.set_yticklabels(edge_labels, fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=90, ha="center")

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Edge Compatibility Score", rotation=270, labelpad=25)

        ax.set_xticks(np.arange(-0.5, n_edges, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_edges, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.2, alpha=0.4)
        ax.tick_params(which="minor", bottom=False, left=False)

        for i in range(n_edges):
            for j in range(n_edges):
                score = score_matrix[i, j]
                if score >= annotate_threshold:
                    ax.text(
                        j,
                        i,
                        f"{score:.2f}",
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=6,
                    )

        ax.set_title(
            "Full Edge-to-Edge Compatibility Matrix (24x24)\n"
            "Rows/Cols: Piece-Edge IDs (P#: T/R/B/L)"
        )
        ax.set_xlabel("Target Edge")
        ax.set_ylabel("Source Edge")
        fig.tight_layout()

        return fig, ax
