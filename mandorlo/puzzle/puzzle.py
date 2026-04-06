"""Puzzle domain model: geometry, grid, and placement constraints."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

from mandorlo.types_ import EdgeType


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
    _edge_types: dict[GridPosition, dict[str, EdgeType]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.geometry.is_fully_known:
            raise ValueError("PuzzleGrid requires a fully known geometry")

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def place(
        self,
        pos: GridPosition,
        piece_id: int,
        edge_types: dict[str, EdgeType] | None = None,
    ) -> None:
        """Place *piece_id* at *pos*, optionally recording its edge types.

        Args:
            pos: Target grid cell.
            piece_id: ID of the piece to place.
            edge_types: Optional mapping of ``{'top'|'right'|'bottom'|'left'}
                → EdgeType`` for the piece being placed.  Stored so that
                neighboring positions can derive interlocking constraints.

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
        if edge_types is not None:
            self._edge_types[pos] = edge_types

    def remove(self, pos: GridPosition) -> int:
        """Remove and return the piece ID at *pos*, clearing stored edge types.

        Raises:
            KeyError: If *pos* has no piece.
        """
        if pos not in self._placements:
            raise KeyError(f"No piece at position {pos}")
        self._edge_types.pop(pos, None)
        return self._placements.pop(pos)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def piece_at(self, pos: GridPosition) -> int | None:
        """Return the piece ID at *pos*, or ``None`` if the cell is empty."""
        return self._placements.get(pos)

    def edge_types_at(self, pos: GridPosition) -> dict[str, EdgeType] | None:
        """Return the stored edge-type map for the piece at *pos*, or ``None``."""
        return self._edge_types.get(pos)

    def neighbor_constraints(self, pos: GridPosition) -> dict[str, EdgeType]:
        """Derive interlocking edge-type requirements from occupied neighbors.

        For each side of *pos* that has an adjacent placed piece whose facing
        edge type is non-FLAT, the complementary type is required on *this*
        piece's corresponding side:

        * Neighbor OUTWARD → this piece needs INWARD on the facing side.
        * Neighbor INWARD  → this piece needs OUTWARD on the facing side.
        * Neighbor FLAT    → no interlocking constraint (handled by geometry).

        Returns:
            Mapping of ``edge_name → required EdgeType`` for this position.
        """
        _complement: dict[EdgeType, EdgeType] = {
            EdgeType.OUTWARD: EdgeType.INWARD,
            EdgeType.INWARD: EdgeType.OUTWARD,
        }
        # Maps: my side → (neighbor offset, neighbor's facing side)
        _neighbors: dict[str, tuple[int, int, str]] = {
            "top": (-1, 0, "bottom"),
            "bottom": (1, 0, "top"),
            "left": (0, -1, "right"),
            "right": (0, 1, "left"),
        }
        required: dict[str, EdgeType] = {}
        for my_side, (dr, dc, their_side) in _neighbors.items():
            neighbor_pos = GridPosition(pos.row + dr, pos.col + dc)
            neighbor_et = self._edge_types.get(neighbor_pos)
            if neighbor_et is None:
                continue
            facing_type = neighbor_et.get(their_side)
            if facing_type is not None and facing_type in _complement:
                required[my_side] = _complement[facing_type]
        return required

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

    required_interlocking_sides: dict[str, EdgeType] = field(default_factory=dict)
    """Mapping of edge_name → required EdgeType derived from placed neighbors.

    Keys are only present when a neighbor's facing edge constrains this position:
    * OUTWARD neighbor  → this piece needs INWARD on the facing side.
    * INWARD  neighbor  → this piece needs OUTWARD on the facing side.
    """

    @property
    def required_flat_count(self) -> int:
        """Number of FLAT edges the piece must have."""
        return len(self.required_flat_sides)

    def is_satisfied_by(
        self,
        flat_sides: set[str],
        actual_edge_types: dict[str, EdgeType] | None = None,
    ) -> bool:
        """Return ``True`` if a piece meets all constraints for this position.

        Args:
            flat_sides: Set of edge names that are FLAT on the candidate piece.
            actual_edge_types: Full ``{edge_name → EdgeType}`` map for the
                candidate piece.  Required only when
                :attr:`required_interlocking_sides` is non-empty.

        Returns:
            ``True`` if all flat-side and interlocking requirements are met.
        """
        if not all(side in flat_sides for side in self.required_flat_sides):
            return False
        if self.required_interlocking_sides:
            actual = actual_edge_types or {}
            if not all(
                actual.get(side) == required_type
                for side, required_type in self.required_interlocking_sides.items()
            ):
                return False
        return True

    def __repr__(self) -> str:
        sides = (
            ", ".join(self.required_flat_sides) if self.required_flat_sides else "none"
        )
        interlock = (
            ", ".join(
                f"{k}:{v.value}" for k, v in self.required_interlocking_sides.items()
            )
            if self.required_interlocking_sides
            else "none"
        )
        return (
            f"PositionConstraints({self.position}, role={self.role.value}, "
            f"flat=[{sides}], interlock=[{interlock}])"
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

        Incorporates both geometry-derived flat-side requirements and
        interlocking requirements from already-placed neighbors.

        Raises:
            ValueError: If geometry is not fully known.
        """
        if not self.geometry.is_fully_known:
            raise ValueError("Geometry must be fully known to derive constraints")
        role = self.geometry.position_role(pos)
        flat_sides = tuple(self.geometry.required_flat_sides(pos))
        interlock: dict[str, EdgeType] = (
            self.grid.neighbor_constraints(pos) if self.grid is not None else {}
        )
        return PositionConstraints(
            position=pos,
            role=role,
            required_flat_sides=flat_sides,
            required_interlocking_sides=interlock,
        )

    def all_constraints(self) -> dict[GridPosition, PositionConstraints]:
        """Return constraints for every position in the puzzle grid."""
        return {pos: self.constraints_for(pos) for pos in self.geometry.positions()}

    def __repr__(self) -> str:
        r, c = self.geometry.rows, self.geometry.cols
        status = "known" if self.geometry.is_fully_known else "unknown"
        return f"Puzzle(geometry={r}x{c}, {status})"
