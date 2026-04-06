"""Border-first puzzle assembly solver.

This solver follows a simple staged strategy:
1. Identify corner/border/interior pieces from edge types.
2. Assemble an outer border loop (greedy over precomputed edge-match scores).
3. Infer grid dimensions from border cardinality.
4. Fill the interior by repeatedly selecting the most constrained empty cell
   and placing the highest-scoring candidate that satisfies constraints.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from mandorlo.puzzle import GridPosition, Puzzle, PuzzleGeometry
from mandorlo.types_ import EdgeFeatures, EdgeMatch, EdgeType, MatchingResult, Piece


@dataclass
class SolverRun:
    """Result bundle for one solver run."""

    puzzle: Puzzle
    corner_piece_ids: list[int]
    border_piece_ids: list[int]
    interior_piece_ids: list[int]
    border_loop_piece_ids: list[int]
    inferred_rows: int
    inferred_cols: int
    steps: list[str]


class BorderFirstSolver:
    """Greedy border-first solver with most-constrained-cell interior filling."""

    _OPPOSITE: dict[str, str] = {
        "top": "bottom",
        "bottom": "top",
        "left": "right",
        "right": "left",
    }

    def build_edge_types_by_piece(
        self,
        *,
        pieces: list[Piece],
        edge_features_list: list[dict[str, EdgeFeatures]],
    ) -> dict[int, dict[str, EdgeType]]:
        """Convert extracted edge features into ``piece_id -> edge_type map``."""
        return self._edge_types_by_piece(pieces, edge_features_list)

    def identify_piece_roles(
        self,
        *,
        edge_types_by_piece: dict[int, dict[str, EdgeType]],
    ) -> tuple[list[int], list[int], list[int]]:
        """Identify corner, border, and interior pieces from flat-edge counts."""
        return self._identify_piece_roles(edge_types_by_piece)

    def assemble_outer_border_loop(
        self,
        *,
        border_piece_ids: list[int],
        corner_piece_ids: list[int],
        edge_types_by_piece: dict[int, dict[str, EdgeType]],
        matching_result: MatchingResult,
    ) -> list[int]:
        """Assemble an ordered outer-border loop over border pieces."""
        return self._assemble_border_loop(
            border_piece_ids=border_piece_ids,
            corner_piece_ids=corner_piece_ids,
            edge_types_by_piece=edge_types_by_piece,
            matches=matching_result.matches,
        )

    def infer_dimensions_from_border(
        self,
        *,
        border_count: int,
        total_pieces: int,
    ) -> tuple[int, int]:
        """Infer ``(rows, cols)`` from border cardinality and piece count."""
        return self._infer_dimensions(
            border_count=border_count, total_pieces=total_pieces
        )

    def solve(
        self,
        *,
        pieces: list[Piece],
        edge_features_list: list[dict[str, EdgeFeatures]],
        matching_result: MatchingResult,
    ) -> SolverRun:
        """Run the full border-first assembly flow."""
        piece_ids = [p.id for p in pieces]
        edge_types_by_piece = self._edge_types_by_piece(pieces, edge_features_list)

        corner_ids, border_ids, interior_ids = self._identify_piece_roles(
            edge_types_by_piece
        )
        steps = [
            (
                "Identified piece roles: "
                f"corners={len(corner_ids)}, border={len(border_ids)}, interior={len(interior_ids)}"
            )
        ]

        border_loop = self._assemble_border_loop(
            border_piece_ids=border_ids,
            corner_piece_ids=corner_ids,
            edge_types_by_piece=edge_types_by_piece,
            matches=matching_result.matches,
        )
        steps.append(f"Assembled border loop with {len(border_loop)} pieces")

        rows, cols = self._infer_dimensions(
            border_count=len(border_ids),
            total_pieces=len(piece_ids),
        )
        steps.append(f"Inferred approximate grid dimensions: {rows}x{cols}")

        puzzle = Puzzle(PuzzleGeometry(rows=rows, cols=cols))
        assert puzzle.grid is not None

        # Place border pieces first in clockwise perimeter order.
        perimeter_positions = self._perimeter_positions(rows, cols)
        for pos, pid in zip(perimeter_positions, border_loop, strict=False):
            puzzle.grid.place(pos, pid, edge_types=edge_types_by_piece[pid])
        steps.append("Placed border loop on puzzle perimeter")

        # Fill remaining positions with most-constrained-first strategy.
        match_lookup = self._match_lookup(matching_result.matches)
        unplaced = set(piece_ids) - set(puzzle.grid.filled_positions().values())

        while unplaced:
            pos = self._most_constrained_empty_cell(puzzle)
            chosen = self._best_candidate_for_position(
                pos=pos,
                puzzle=puzzle,
                candidate_piece_ids=unplaced,
                edge_types_by_piece=edge_types_by_piece,
                match_lookup=match_lookup,
            )
            if chosen is None:
                raise RuntimeError(
                    f"Could not find feasible candidate for position {pos}"
                )
            puzzle.grid.place(pos, chosen, edge_types=edge_types_by_piece[chosen])
            unplaced.remove(chosen)
            constraints = puzzle.constraints_for(pos)
            steps.append(
                f"Interior step: placed piece {chosen} at {pos} "
                f"(flat={constraints.required_flat_count}, "
                f"interlocking={len(constraints.required_interlocking_sides)})"
            )

        steps.append("Filled interior using most constrained empty cell strategy")

        return SolverRun(
            puzzle=puzzle,
            corner_piece_ids=corner_ids,
            border_piece_ids=border_ids,
            interior_piece_ids=interior_ids,
            border_loop_piece_ids=border_loop,
            inferred_rows=rows,
            inferred_cols=cols,
            steps=steps,
        )

    @staticmethod
    def _edge_types_by_piece(
        pieces: list[Piece],
        edge_features_list: list[dict[str, EdgeFeatures]],
    ) -> dict[int, dict[str, EdgeType]]:
        return {
            piece.id: {
                edge_name: edge_features.edge_type
                for edge_name, edge_features in edge_map.items()
            }
            for piece, edge_map in zip(pieces, edge_features_list, strict=True)
        }

    @staticmethod
    def _identify_piece_roles(
        edge_types_by_piece: dict[int, dict[str, EdgeType]],
    ) -> tuple[list[int], list[int], list[int]]:
        corner_ids: list[int] = []
        border_ids: list[int] = []
        interior_ids: list[int] = []

        for piece_id, edge_types in edge_types_by_piece.items():
            n_flat = sum(1 for t in edge_types.values() if t == EdgeType.FLAT)
            if n_flat >= 2:
                corner_ids.append(piece_id)
                border_ids.append(piece_id)
            elif n_flat == 1:
                border_ids.append(piece_id)
            else:
                interior_ids.append(piece_id)

        corner_ids.sort()
        border_ids.sort()
        interior_ids.sort()
        return corner_ids, border_ids, interior_ids

    def _assemble_border_loop(
        self,
        *,
        border_piece_ids: list[int],
        corner_piece_ids: list[int],
        edge_types_by_piece: dict[int, dict[str, EdgeType]],
        matches: list[EdgeMatch],
    ) -> list[int]:
        """Greedily order border pieces into a loop-like traversal."""
        border_set = set(border_piece_ids)
        adjacency: dict[int, list[tuple[int, float, str, str]]] = defaultdict(list)

        for m in matches:
            if m.piece_a_id in border_set and m.piece_b_id in border_set:
                a_type = edge_types_by_piece[m.piece_a_id].get(m.edge_a)
                b_type = edge_types_by_piece[m.piece_b_id].get(m.edge_b)
                if a_type == EdgeType.FLAT or b_type == EdgeType.FLAT:
                    continue
                adjacency[m.piece_a_id].append(
                    (m.piece_b_id, m.confidence, m.edge_a, m.edge_b)
                )
                adjacency[m.piece_b_id].append(
                    (m.piece_a_id, m.confidence, m.edge_b, m.edge_a)
                )

        for pid in adjacency:
            adjacency[pid].sort(key=lambda x: (-x[1], x[0]))

        if not corner_piece_ids:
            raise RuntimeError("No corner piece found; cannot start border assembly")

        start = corner_piece_ids[0]
        loop = [start]
        used = {start}
        current = start

        while len(loop) < len(border_piece_ids):
            next_pid: int | None = None
            for candidate_pid, _score, _edge_a, _edge_b in adjacency.get(current, []):
                if candidate_pid in used:
                    continue
                next_pid = candidate_pid
                break

            if next_pid is None:
                remaining = sorted(border_set - used)
                if not remaining:
                    break
                next_pid = remaining[0]

            loop.append(next_pid)
            used.add(next_pid)
            current = next_pid

        return loop

    @staticmethod
    def _infer_dimensions(border_count: int, total_pieces: int) -> tuple[int, int]:
        """Infer integer (rows, cols) from border cardinality and total count.

        For a rectangular grid:
            border_count = 2 * rows + 2 * cols - 4
            total_pieces = rows * cols
        """
        if border_count < 4:
            raise ValueError("border_count must be >= 4")
        s = (border_count + 4) // 2  # rows + cols

        candidates: list[tuple[int, int]] = []
        for rows in range(1, s):
            cols = s - rows
            if rows * cols == total_pieces:
                candidates.append((rows, cols))

        if candidates:
            # Prefer landscape-ish orientation only for determinism.
            candidates.sort(key=lambda rc: (abs(rc[0] - rc[1]), rc[0]))
            return candidates[0]

        # Fallback: closest factorization by area only.
        factors: list[tuple[int, int]] = []
        for rows in range(1, total_pieces + 1):
            if total_pieces % rows == 0:
                factors.append((rows, total_pieces // rows))
        factors.sort(key=lambda rc: abs(rc[0] - rc[1]))
        return factors[0]

    @staticmethod
    def _perimeter_positions(rows: int, cols: int) -> list[GridPosition]:
        """Return clockwise perimeter positions from top-left."""
        if rows <= 0 or cols <= 0:
            return []
        if rows == 1:
            return [GridPosition(0, c) for c in range(cols)]
        if cols == 1:
            return [GridPosition(r, 0) for r in range(rows)]

        top = [GridPosition(0, c) for c in range(cols)]
        right = [GridPosition(r, cols - 1) for r in range(1, rows - 1)]
        bottom = [GridPosition(rows - 1, c) for c in range(cols - 1, -1, -1)]
        left = [GridPosition(r, 0) for r in range(rows - 2, 0, -1)]
        return top + right + bottom + left

    @staticmethod
    def _match_lookup(
        matches: list[EdgeMatch],
    ) -> dict[tuple[int, str, int, str], float]:
        lookup: dict[tuple[int, str, int, str], float] = {}
        for m in matches:
            k1 = (m.piece_a_id, m.edge_a, m.piece_b_id, m.edge_b)
            k2 = (m.piece_b_id, m.edge_b, m.piece_a_id, m.edge_a)
            lookup[k1] = max(lookup.get(k1, 0.0), m.confidence)
            lookup[k2] = max(lookup.get(k2, 0.0), m.confidence)
        return lookup

    def _most_constrained_empty_cell(self, puzzle: Puzzle) -> GridPosition:
        assert puzzle.grid is not None
        best: tuple[int, int, GridPosition] | None = None

        for pos in puzzle.grid.empty_positions():
            constraints = puzzle.constraints_for(pos)
            # Most constrained first: interlocking requirements, then flat requirements.
            key = (
                len(constraints.required_interlocking_sides),
                constraints.required_flat_count,
            )
            if best is None or key > (best[0], best[1]):
                best = (key[0], key[1], pos)

        if best is None:
            raise RuntimeError("No empty positions available")
        return best[2]

    def _best_candidate_for_position(
        self,
        *,
        pos: GridPosition,
        puzzle: Puzzle,
        candidate_piece_ids: set[int],
        edge_types_by_piece: dict[int, dict[str, EdgeType]],
        match_lookup: dict[tuple[int, str, int, str], float],
    ) -> int | None:
        constraints = puzzle.constraints_for(pos)
        ranked: list[tuple[float, int]] = []

        for piece_id in sorted(candidate_piece_ids):
            edge_types = edge_types_by_piece[piece_id]
            flat_sides = {s for s, t in edge_types.items() if t == EdgeType.FLAT}
            if not constraints.is_satisfied_by(flat_sides, edge_types):
                continue

            score = self._local_compatibility_score(
                pos=pos,
                piece_id=piece_id,
                puzzle=puzzle,
                match_lookup=match_lookup,
            )
            ranked.append((score, piece_id))

        if not ranked:
            return None

        ranked.sort(key=lambda x: (-x[0], x[1]))
        return ranked[0][1]

    def _local_compatibility_score(
        self,
        *,
        pos: GridPosition,
        piece_id: int,
        puzzle: Puzzle,
        match_lookup: dict[tuple[int, str, int, str], float],
    ) -> float:
        assert puzzle.grid is not None
        neighbors = [
            ("top", GridPosition(pos.row - 1, pos.col)),
            ("right", GridPosition(pos.row, pos.col + 1)),
            ("bottom", GridPosition(pos.row + 1, pos.col)),
            ("left", GridPosition(pos.row, pos.col - 1)),
        ]

        total = 0.0
        for my_side, npos in neighbors:
            neighbor_piece_id = puzzle.grid.piece_at(npos)
            if neighbor_piece_id is None:
                continue
            neighbor_side = self._OPPOSITE[my_side]
            total += match_lookup.get(
                (piece_id, my_side, neighbor_piece_id, neighbor_side), 0.0
            )
        return total
