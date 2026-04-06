"""Unit tests for puzzle domain model: geometry, grid, and placement constraints."""

import pytest

from mandorlo.puzzle import (
    GridPosition,
    PositionConstraints,
    PositionRole,
    Puzzle,
    PuzzleGeometry,
    PuzzleGrid,
)
from mandorlo.types_ import EdgeType

# ---------------------------------------------------------------------------
# PuzzleGeometry
# ---------------------------------------------------------------------------


class TestPuzzleGeometry:
    def test_fully_known_when_both_dimensions_set(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.is_fully_known is True

    def test_not_fully_known_when_either_dimension_missing(self) -> None:
        assert PuzzleGeometry(rows=3).is_fully_known is False
        assert PuzzleGeometry(cols=4).is_fully_known is False
        assert PuzzleGeometry().is_fully_known is False

    def test_piece_count(self) -> None:
        assert PuzzleGeometry(rows=3, cols=4).piece_count == 12
        assert PuzzleGeometry(rows=2, cols=3).piece_count == 6

    def test_piece_count_unknown_when_geometry_incomplete(self) -> None:
        assert PuzzleGeometry(rows=3).piece_count is None

    def test_rejects_non_positive_dimensions(self) -> None:
        with pytest.raises(ValueError):
            PuzzleGeometry(rows=0, cols=4)
        with pytest.raises(ValueError):
            PuzzleGeometry(rows=3, cols=-1)

    def test_positions_yields_all_cells_row_major(self) -> None:
        geom = PuzzleGeometry(rows=2, cols=3)
        positions = list(geom.positions())
        assert positions == [
            GridPosition(0, 0),
            GridPosition(0, 1),
            GridPosition(0, 2),
            GridPosition(1, 0),
            GridPosition(1, 1),
            GridPosition(1, 2),
        ]

    def test_positions_raises_without_complete_geometry(self) -> None:
        with pytest.raises(ValueError):
            list(PuzzleGeometry(rows=3).positions())

    # --- role classification -------------------------------------------------

    def test_corners_classified_correctly(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        for pos in [
            GridPosition(0, 0),
            GridPosition(0, 3),
            GridPosition(2, 0),
            GridPosition(2, 3),
        ]:
            assert geom.position_role(pos) == PositionRole.CORNER

    def test_border_non_corner_classified_as_edge(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        border_non_corners = [
            GridPosition(0, 1),
            GridPosition(0, 2),  # top edge
            GridPosition(2, 1),
            GridPosition(2, 2),  # bottom edge
            GridPosition(1, 0),  # left edge
            GridPosition(1, 3),  # right edge
        ]
        for pos in border_non_corners:
            assert geom.position_role(pos) == PositionRole.EDGE, pos

    def test_interior_classified_correctly(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.position_role(GridPosition(1, 1)) == PositionRole.INTERIOR
        assert geom.position_role(GridPosition(1, 2)) == PositionRole.INTERIOR

    def test_role_raises_without_complete_geometry(self) -> None:
        with pytest.raises(ValueError):
            PuzzleGeometry(rows=3).position_role(GridPosition(0, 0))

    def test_role_raises_for_out_of_bounds_position(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        with pytest.raises(ValueError):
            geom.position_role(GridPosition(5, 0))

    # --- required flat sides -------------------------------------------------

    def test_corner_top_left_requires_top_and_left(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert set(geom.required_flat_sides(GridPosition(0, 0))) == {"top", "left"}

    def test_corner_top_right_requires_top_and_right(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert set(geom.required_flat_sides(GridPosition(0, 3))) == {"top", "right"}

    def test_corner_bottom_left_requires_bottom_and_left(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert set(geom.required_flat_sides(GridPosition(2, 0))) == {"bottom", "left"}

    def test_corner_bottom_right_requires_bottom_and_right(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert set(geom.required_flat_sides(GridPosition(2, 3))) == {"bottom", "right"}

    def test_top_edge_piece_requires_only_top(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.required_flat_sides(GridPosition(0, 1)) == ["top"]

    def test_bottom_edge_piece_requires_only_bottom(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.required_flat_sides(GridPosition(2, 2)) == ["bottom"]

    def test_left_edge_piece_requires_only_left(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.required_flat_sides(GridPosition(1, 0)) == ["left"]

    def test_right_edge_piece_requires_only_right(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.required_flat_sides(GridPosition(1, 3)) == ["right"]

    def test_interior_requires_no_flat_sides(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.required_flat_sides(GridPosition(1, 1)) == []

    def test_required_flat_edge_count_matches_sides(self) -> None:
        geom = PuzzleGeometry(rows=3, cols=4)
        assert geom.required_flat_edge_count(GridPosition(0, 0)) == 2  # corner
        assert geom.required_flat_edge_count(GridPosition(0, 1)) == 1  # edge
        assert geom.required_flat_edge_count(GridPosition(1, 1)) == 0  # interior


# ---------------------------------------------------------------------------
# PuzzleGrid
# ---------------------------------------------------------------------------


class TestPuzzleGrid:
    def _grid_3x4(self) -> PuzzleGrid:
        return PuzzleGrid(PuzzleGeometry(rows=3, cols=4))

    def test_place_and_retrieve_piece(self) -> None:
        grid = self._grid_3x4()
        grid.place(GridPosition(0, 0), piece_id=7)
        assert grid.piece_at(GridPosition(0, 0)) == 7

    def test_empty_position_returns_none(self) -> None:
        grid = self._grid_3x4()
        assert grid.piece_at(GridPosition(1, 1)) is None

    def test_placing_twice_at_same_position_raises(self) -> None:
        grid = self._grid_3x4()
        grid.place(GridPosition(0, 0), piece_id=1)
        with pytest.raises(ValueError, match="already occupied"):
            grid.place(GridPosition(0, 0), piece_id=2)

    def test_place_out_of_bounds_raises(self) -> None:
        grid = self._grid_3x4()
        with pytest.raises(ValueError):
            grid.place(GridPosition(10, 0), piece_id=1)

    def test_remove_returns_piece_id(self) -> None:
        grid = self._grid_3x4()
        grid.place(GridPosition(1, 2), piece_id=5)
        removed = grid.remove(GridPosition(1, 2))
        assert removed == 5
        assert grid.piece_at(GridPosition(1, 2)) is None

    def test_remove_from_empty_raises(self) -> None:
        grid = self._grid_3x4()
        with pytest.raises(KeyError):
            grid.remove(GridPosition(0, 0))

    def test_position_of_returns_correct_position(self) -> None:
        grid = self._grid_3x4()
        grid.place(GridPosition(2, 3), piece_id=99)
        assert grid.position_of(99) == GridPosition(2, 3)

    def test_position_of_unplaced_piece_returns_none(self) -> None:
        grid = self._grid_3x4()
        assert grid.position_of(42) is None

    def test_is_complete_false_when_partially_filled(self) -> None:
        grid = self._grid_3x4()
        grid.place(GridPosition(0, 0), piece_id=0)
        assert grid.is_complete() is False

    def test_is_complete_true_when_all_positions_filled(self) -> None:
        geom = PuzzleGeometry(rows=2, cols=2)
        grid = PuzzleGrid(geom)
        for i, pos in enumerate(geom.positions()):
            grid.place(pos, piece_id=i)
        assert grid.is_complete() is True

    def test_empty_positions_decreases_as_pieces_are_placed(self) -> None:
        grid = self._grid_3x4()
        assert len(grid.empty_positions()) == 12
        grid.place(GridPosition(0, 0), piece_id=0)
        assert len(grid.empty_positions()) == 11

    def test_filled_positions_snapshot(self) -> None:
        grid = self._grid_3x4()
        grid.place(GridPosition(0, 1), piece_id=3)
        snapshot = grid.filled_positions()
        assert snapshot == {GridPosition(0, 1): 3}

    def test_requires_fully_known_geometry(self) -> None:
        with pytest.raises(ValueError):
            PuzzleGrid(PuzzleGeometry(rows=3))


# ---------------------------------------------------------------------------
# PositionConstraints
# ---------------------------------------------------------------------------


class TestPositionConstraints:
    def test_is_satisfied_when_required_sides_present(self) -> None:
        c = PositionConstraints(
            position=GridPosition(0, 0),
            role=PositionRole.CORNER,
            required_flat_sides=("top", "left"),
        )
        assert c.is_satisfied_by({"top", "left", "right"}) is True

    def test_not_satisfied_when_required_side_absent(self) -> None:
        c = PositionConstraints(
            position=GridPosition(0, 0),
            role=PositionRole.CORNER,
            required_flat_sides=("top", "left"),
        )
        assert c.is_satisfied_by({"top"}) is False

    def test_interior_constraint_satisfied_by_any_input(self) -> None:
        c = PositionConstraints(
            position=GridPosition(1, 1),
            role=PositionRole.INTERIOR,
            required_flat_sides=(),
        )
        assert c.is_satisfied_by(set()) is True
        assert c.is_satisfied_by({"top"}) is True

    def test_required_flat_count_matches_sides(self) -> None:
        c = PositionConstraints(
            position=GridPosition(0, 0),
            role=PositionRole.CORNER,
            required_flat_sides=("top", "left"),
        )
        assert c.required_flat_count == 2

    def test_interlocking_constraint_satisfied_when_type_matches(self) -> None:
        c = PositionConstraints(
            position=GridPosition(1, 1),
            role=PositionRole.INTERIOR,
            required_flat_sides=(),
            required_interlocking_sides={"left": EdgeType.INWARD},
        )
        assert c.is_satisfied_by(set(), {"left": EdgeType.INWARD}) is True

    def test_interlocking_constraint_not_satisfied_when_wrong_type(self) -> None:
        c = PositionConstraints(
            position=GridPosition(1, 1),
            role=PositionRole.INTERIOR,
            required_flat_sides=(),
            required_interlocking_sides={"left": EdgeType.INWARD},
        )
        assert c.is_satisfied_by(set(), {"left": EdgeType.OUTWARD}) is False

    def test_no_interlocking_constraints_by_default(self) -> None:
        c = PositionConstraints(
            position=GridPosition(1, 1),
            role=PositionRole.INTERIOR,
            required_flat_sides=(),
        )
        assert c.required_interlocking_sides == {}


# ---------------------------------------------------------------------------
# Puzzle
# ---------------------------------------------------------------------------


class TestPuzzle:
    def test_puzzle_with_known_geometry_builds_grid(self) -> None:
        puzzle = Puzzle(PuzzleGeometry(rows=2, cols=3))
        assert puzzle.grid is not None
        assert puzzle.grid.is_complete() is False

    def test_puzzle_with_unknown_geometry_has_no_grid(self) -> None:
        puzzle = Puzzle(PuzzleGeometry())
        assert puzzle.grid is None

    def test_set_geometry_builds_grid(self) -> None:
        puzzle = Puzzle(PuzzleGeometry())
        puzzle.set_geometry(rows=2, cols=3)
        assert puzzle.geometry.is_fully_known is True
        assert puzzle.grid is not None

    def test_constraints_for_corner_position(self) -> None:
        puzzle = Puzzle(PuzzleGeometry(rows=2, cols=3))
        c = puzzle.constraints_for(GridPosition(0, 0))
        assert c.role == PositionRole.CORNER
        assert set(c.required_flat_sides) == {"top", "left"}

    def test_constraints_for_raises_without_geometry(self) -> None:
        puzzle = Puzzle(PuzzleGeometry())
        with pytest.raises(ValueError):
            puzzle.constraints_for(GridPosition(0, 0))

    def test_all_constraints_returns_one_per_position(self) -> None:
        puzzle = Puzzle(PuzzleGeometry(rows=2, cols=3))
        constraints = puzzle.all_constraints()
        assert len(constraints) == 6

    def test_all_constraints_correct_roles_for_2x3(self) -> None:
        puzzle = Puzzle(PuzzleGeometry(rows=2, cols=3))
        constraints = puzzle.all_constraints()
        corners = [
            pos for pos, c in constraints.items() if c.role == PositionRole.CORNER
        ]
        edges = [pos for pos, c in constraints.items() if c.role == PositionRole.EDGE]
        interior = [
            pos for pos, c in constraints.items() if c.role == PositionRole.INTERIOR
        ]

        assert len(corners) == 4
        assert len(edges) == 2  # top-middle and bottom-middle only
        assert len(interior) == 0  # 2-row grid has no interior


# ---------------------------------------------------------------------------
# Neighbor (interlocking) constraints via PuzzleGrid
# ---------------------------------------------------------------------------


class TestNeighborConstraints:
    """Verify that placing a piece with known edge types generates correct
    interlocking constraints for its unoccupied neighbors."""

    _SIDES = ("top", "right", "bottom", "left")
    _OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}

    def _make_edge_types(self, **kwargs: EdgeType) -> dict[str, EdgeType]:
        """Build a full edge-type dict, defaulting unknown sides to FLAT."""
        return {s: kwargs.get(s, EdgeType.FLAT) for s in self._SIDES}

    # -- PuzzleGrid stores edge types -----------------------------------------

    def test_grid_stores_edge_types_on_place(self) -> None:
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        et = self._make_edge_types(right=EdgeType.OUTWARD, bottom=EdgeType.INWARD)
        grid.place(GridPosition(1, 1), piece_id=0, edge_types=et)
        assert grid.edge_types_at(GridPosition(1, 1)) == et

    def test_edge_types_absent_before_place(self) -> None:
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        assert grid.edge_types_at(GridPosition(0, 0)) is None

    def test_edge_types_cleared_on_remove(self) -> None:
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        et = self._make_edge_types(right=EdgeType.OUTWARD)
        grid.place(GridPosition(0, 0), piece_id=5, edge_types=et)
        grid.remove(GridPosition(0, 0))
        assert grid.edge_types_at(GridPosition(0, 0)) is None

    # -- neighbor_constraints -------------------------------------------------

    def test_no_constraints_when_neighbors_unknown(self) -> None:
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        assert grid.neighbor_constraints(GridPosition(1, 1)) == {}

    def test_outward_neighbor_right_requires_inward_left(self) -> None:
        # Place piece at (1,1) with OUTWARD right edge.
        # The piece at (1,2) must have INWARD left.
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        et = self._make_edge_types(right=EdgeType.OUTWARD)
        grid.place(GridPosition(1, 1), piece_id=0, edge_types=et)

        nc = grid.neighbor_constraints(GridPosition(1, 2))
        assert nc == {"left": EdgeType.INWARD}

    def test_inward_neighbor_top_requires_outward_bottom(self) -> None:
        # Place piece at (2,0) with INWARD top edge.
        # The piece at (1,0) above must have OUTWARD bottom.
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        et = self._make_edge_types(top=EdgeType.INWARD)
        grid.place(GridPosition(2, 0), piece_id=1, edge_types=et)

        nc = grid.neighbor_constraints(GridPosition(1, 0))
        assert nc == {"bottom": EdgeType.OUTWARD}

    def test_flat_neighbor_does_not_produce_interlocking_constraint(self) -> None:
        # FLAT edges on a neighbor are border edges; they don't cause an
        # interlocking requirement on the opposite side.
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        et = self._make_edge_types(right=EdgeType.FLAT)
        grid.place(GridPosition(1, 1), piece_id=0, edge_types=et)

        nc = grid.neighbor_constraints(GridPosition(1, 2))
        assert "left" not in nc

    def test_multiple_neighbors_combined(self) -> None:
        # Place two pieces; confirm both constraints appear for the target.
        grid = PuzzleGrid(PuzzleGeometry(rows=3, cols=3))
        grid.place(
            GridPosition(1, 0),
            piece_id=0,
            edge_types=self._make_edge_types(right=EdgeType.OUTWARD),
        )
        grid.place(
            GridPosition(0, 1),
            piece_id=1,
            edge_types=self._make_edge_types(bottom=EdgeType.INWARD),
        )
        nc = grid.neighbor_constraints(GridPosition(1, 1))
        assert nc["left"] == EdgeType.INWARD
        assert nc["top"] == EdgeType.OUTWARD

    # -- Puzzle.constraints_for includes neighbor constraints -----------------

    def test_puzzle_constraints_include_neighbor_interlocking(self) -> None:
        puzzle = Puzzle(PuzzleGeometry(rows=3, cols=3))
        assert puzzle.grid is not None
        puzzle.grid.place(
            GridPosition(1, 1),
            piece_id=0,
            edge_types=self._make_edge_types(right=EdgeType.OUTWARD),
        )
        c = puzzle.constraints_for(GridPosition(1, 2))
        assert c.required_interlocking_sides == {"left": EdgeType.INWARD}

    def test_is_satisfied_by_checks_both_flat_and_interlocking(self) -> None:
        puzzle = Puzzle(PuzzleGeometry(rows=3, cols=3))
        assert puzzle.grid is not None
        # Place a piece at (0,1): OUTWARD bottom neighbor, so (1,1) needs INWARD top.
        puzzle.grid.place(
            GridPosition(0, 1),
            piece_id=0,
            edge_types=self._make_edge_types(bottom=EdgeType.OUTWARD),
        )
        c = puzzle.constraints_for(GridPosition(1, 1))

        # Satisfies interlocking only — no flat required (interior in 3x3)
        assert c.is_satisfied_by(set(), {"top": EdgeType.INWARD}) is True
        assert c.is_satisfied_by(set(), {"top": EdgeType.OUTWARD}) is False
