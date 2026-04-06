"""Puzzle domain model: geometry, grid, and placement constraints."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum


class PositionRole(Enum):
    """Role of a grid cell based on its location within the puzzle."""

    CORNER = "corner"
    """Two border edges — must have two FLAT sides."""

    EDGE = "edge"
    """One border edge — must have exactly one FLAT side."""

    INTERIOR = "interior"
    """No border edges — all sides are interlocking."""


@dataclass(frozen=True)
class GridPosition:
    """An immutable (row, col) coordinate in the puzzle grid (0-indexed)."""

    row: int
    col: int

    def __repr__(self) -> str:
        return f"GridPosition({self.row}, {self.col})"


@dataclass
class PuzzleGeometry:
    """Puzzle grid dimensions.  Either dimension can be ``None`` when not yet known."""

    rows: int | None = None
    cols: int | None = None

    def __post_init__(self) -> None:
        if self.rows is not None and self.rows <= 0:
            raise ValueError("rows must be a positive integer")
        if self.cols is not None and self.cols <= 0:
            raise ValueError("cols must be a positive integer")

    @property
    def is_fully_known(self) -> bool:
        """True when both rows and cols are set."""
        return self.rows is not None and self.cols is not None

    @property
    def piece_count(self) -> int | None:
        """Total number of cells, or ``None`` when geometry is incomplete."""
        if not self.is_fully_known:
            return None
        return self.rows * self.cols  # type: ignore[operator]

    def positions(self) -> Iterator[GridPosition]:
        """Yield every grid position in row-major order."""
        if not self.is_fully_known:
            raise ValueError("Cannot enumerate positions without complete geometry")
        for r in range(self.rows):  # type: ignore[arg-type]
            for c in range(self.cols):  # type: ignore[arg-type]
                yield GridPosition(r, c)

    def position_role(self, pos: GridPosition) -> PositionRole:
        """Return the :class:`PositionRole` for *pos*.

        Raises:
            ValueError: If geometry is incomplete or *pos* is out of bounds.
        """
        rows, cols = self._require_known()
        self._check_bounds(pos, rows, cols)

        border_count = sum(
            [
                pos.row == 0,
                pos.row == rows - 1,
                pos.col == 0,
                pos.col == cols - 1,
            ]
        )
        if border_count >= 2:
            return PositionRole.CORNER
        if border_count == 1:
            return PositionRole.EDGE
        return PositionRole.INTERIOR

    def required_flat_sides(self, pos: GridPosition) -> list[str]:
        """Return the edge names (``'top'``, ``'right'``, ``'bottom'``, ``'left'``)
        that must be FLAT for a piece placed at *pos*.

        Raises:
            ValueError: If geometry is incomplete or *pos* is out of bounds.
        """
        rows, cols = self._require_known()
        self._check_bounds(pos, rows, cols)

        sides: list[str] = []
        if pos.row == 0:
            sides.append("top")
        if pos.row == rows - 1:
            sides.append("bottom")
        if pos.col == 0:
            sides.append("left")
        if pos.col == cols - 1:
            sides.append("right")
        return sides

    def required_flat_edge_count(self, pos: GridPosition) -> int:
        """Convenience wrapper: number of FLAT sides required at *pos*."""
        return len(self.required_flat_sides(pos))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _require_known(self) -> tuple[int, int]:
        if not self.is_fully_known:
            raise ValueError("Operation requires a fully known geometry")
        assert self.rows is not None and self.cols is not None
        return self.rows, self.cols

    @staticmethod
    def _check_bounds(pos: GridPosition, rows: int, cols: int) -> None:
        if not (0 <= pos.row < rows and 0 <= pos.col < cols):
            raise ValueError(f"Position {pos} is outside {rows}x{cols} grid")


@dataclass
class PuzzleGrid:
    """Maps :class:`GridPosition` coordinates to piece IDs.

    Requires a fully-known :class:`PuzzleGeometry` at construction time.
    """

    geometry: PuzzleGeometry
    _placements: dict[GridPosition, int] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.geometry.is_fully_known:
            raise ValueError("PuzzleGrid requires a fully known geometry")

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def place(self, pos: GridPosition, piece_id: int) -> None:
        """Place *piece_id* at *pos*.

        Raises:
            ValueError: If *pos* is out of bounds or already occupied.
        """
        rows, cols = self.geometry.rows, self.geometry.cols
        assert rows is not None and cols is not None
        if not (0 <= pos.row < rows and 0 <= pos.col < cols):
            raise ValueError(f"Position {pos} is outside {rows}x{cols} grid")
        if pos in self._placements:
            raise ValueError(
                f"Position {pos} is already occupied by piece {self._placements[pos]}"
            )
        self._placements[pos] = piece_id

    def remove(self, pos: GridPosition) -> int:
        """Remove and return the piece ID at *pos*.

        Raises:
            KeyError: If *pos* has no piece.
        """
        if pos not in self._placements:
            raise KeyError(f"No piece at position {pos}")
        return self._placements.pop(pos)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def piece_at(self, pos: GridPosition) -> int | None:
        """Return the piece ID at *pos*, or ``None`` if the cell is empty."""
        return self._placements.get(pos)

    def position_of(self, piece_id: int) -> GridPosition | None:
        """Return the position of *piece_id*, or ``None`` if not placed."""
        for pos, pid in self._placements.items():
            if pid == piece_id:
                return pos
        return None

    def is_complete(self) -> bool:
        """True when every grid cell contains a piece."""
        assert self.geometry.rows is not None and self.geometry.cols is not None
        return len(self._placements) == self.geometry.rows * self.geometry.cols

    def empty_positions(self) -> list[GridPosition]:
        """Return all positions not yet filled, in row-major order."""
        return [p for p in self.geometry.positions() if p not in self._placements]

    def filled_positions(self) -> dict[GridPosition, int]:
        """Return a copy of the current position → piece-id mapping."""
        return dict(self._placements)

    def __repr__(self) -> str:
        r, c = self.geometry.rows, self.geometry.cols
        placed = len(self._placements)
        total = (r or 0) * (c or 0)
        return f"PuzzleGrid({r}x{c}, {placed}/{total} placed)"


@dataclass(frozen=True)
class PositionConstraints:
    """Edge-type constraints that a piece must satisfy at a given grid position."""

    position: GridPosition
    role: PositionRole
    required_flat_sides: tuple[str, ...]
    """Ordered tuple of edge names that must be FLAT (e.g. ``('top', 'left')``)."""

    @property
    def required_flat_count(self) -> int:
        """Number of FLAT edges the piece must have."""
        return len(self.required_flat_sides)

    def is_satisfied_by(self, flat_sides: set[str]) -> bool:
        """Return ``True`` if *flat_sides* includes every required side."""
        return all(side in flat_sides for side in self.required_flat_sides)

    def __repr__(self) -> str:
        sides = (
            ", ".join(self.required_flat_sides) if self.required_flat_sides else "none"
        )
        return (
            f"PositionConstraints({self.position}, role={self.role.value}, "
            f"flat=[{sides}])"
        )


@dataclass
class Puzzle:
    """Top-level puzzle model: geometry, grid, and per-position constraints.

    When the geometry is not yet fully known, :attr:`grid` is ``None``.
    Call :meth:`set_geometry` once the dimensions become known to initialise
    the grid.
    """

    geometry: PuzzleGeometry
    grid: PuzzleGrid | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.grid = PuzzleGrid(self.geometry) if self.geometry.is_fully_known else None

    def set_geometry(self, rows: int, cols: int) -> None:
        """Set or update the puzzle dimensions and (re-)build the grid."""
        self.geometry = PuzzleGeometry(rows=rows, cols=cols)
        self.grid = PuzzleGrid(self.geometry)

    def constraints_for(self, pos: GridPosition) -> PositionConstraints:
        """Return the :class:`PositionConstraints` for *pos*.

        Raises:
            ValueError: If geometry is not fully known.
        """
        if not self.geometry.is_fully_known:
            raise ValueError("Geometry must be fully known to derive constraints")
        role = self.geometry.position_role(pos)
        flat_sides = tuple(self.geometry.required_flat_sides(pos))
        return PositionConstraints(
            position=pos, role=role, required_flat_sides=flat_sides
        )

    def all_constraints(self) -> dict[GridPosition, PositionConstraints]:
        """Return constraints for every position in the puzzle grid."""
        return {pos: self.constraints_for(pos) for pos in self.geometry.positions()}

    def __repr__(self) -> str:
        r, c = self.geometry.rows, self.geometry.cols
        status = "known" if self.geometry.is_fully_known else "unknown"
        return f"Puzzle(geometry={r}x{c}, {status})"
