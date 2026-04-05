# Matching Design (Phase 1 Baseline)

## Goal

Define a simple, inspectable, deterministic matching stage that takes segmented pieces plus descriptors and returns ranked candidate neighbors.

This is a Phase 1 baseline for clear images. It is intentionally classical CV and test-first.

## Inputs And Outputs

### Input

- Segmented pieces from segmentation stage
- Per-piece descriptors from descriptor stage

Expected structures:
- Piece: contour, crop, bounding box, id
- PieceDescriptor: area, perimeter, aspect_ratio, hu_moments

### Output

- Pairwise candidate matches sorted by score (highest first)
- Optional top-k candidates per piece

Suggested data classes:

```python
@dataclass
class MatchCandidate:
    piece_a_id: int
    piece_b_id: int
    score: float
    shape_score: float
    hu_score: float
    area_ratio: float
```

```python
@dataclass
class MatchResult:
    candidates: list[MatchCandidate]
    by_piece: dict[int, list[MatchCandidate]]
```

## Baseline Matching Strategy

Use descriptor similarity only (no edge-side classification yet). This is enough for the current clear 2x3 fixture and gives deterministic behavior.

### Step 1: Build Comparable Feature Vectors

For each piece:
- area (scalar)
- perimeter (scalar)
- aspect_ratio (scalar)
- hu_moments (7D vector)

Normalize scalar features over the puzzle image set:
- min-max scaling to [0, 1]

Use log transform for Hu moments stability:
- signed log transform of absolute values with epsilon guard

### Step 2: Pairwise Scoring

For every unordered pair (A, B):
- compute shape score from normalized scalar distance
- compute Hu score from vector distance
- combine with fixed weights

Score formula:

- Let scalar distance be d_scalar in [0, inf)
- Let Hu distance be d_hu in [0, inf)
- Convert distances to similarities with s = 1 / (1 + d)

Combined score:
- score = w_shape * s_scalar + w_hu * s_hu
- default weights: w_shape = 0.4, w_hu = 0.6

This keeps score in [0, 1]. Higher is better.

### Step 3: Produce Ranked Candidates

- Store both directions (A -> B and B -> A) in by_piece
- Sort descending by score
- Optionally keep top-k per piece (default k=3 for Phase 1)

## Determinism Rules

To keep tests stable:
- sort input pieces by piece id before matching
- tie-break candidate sorting by:
  1) score descending
  2) piece_b_id ascending

## Constraints For Phase 1

- No side-specific matching (top/right/bottom/left) yet
- No global consistency optimization yet
- No color-texture descriptor yet
- No learned model

This stage only ranks plausible neighbors. Assembly will use this ranking in a later phase.

## Proposed Module API

Target module: mandorlo/features/matcher.py

```python
class PieceMatcher:
    def __init__(
        self, w_shape: float = 0.4, w_hu: float = 0.6, top_k: int = 3
    ) -> None: ...

    def match(self, descriptors: list[PieceDescriptor]) -> MatchResult: ...

    def score_pair(self, a: PieceDescriptor, b: PieceDescriptor) -> MatchCandidate: ...
```

## Test Plan (TDD)

### Unit Tests

1. score_pair returns score in [0, 1]
2. identical descriptors produce near-max score
3. clearly different descriptors produce lower score
4. deterministic ordering when scores tie

### Integration Tests

1. segment -> describe -> match returns candidates for all pieces
2. each piece has at least one candidate
3. top-k size is respected
4. output ordering is deterministic across runs

### Regression Tests (later)

- capture any bug where candidate ordering changes unexpectedly
- capture any NaN/infinite score caused by Hu moments edge cases

## Acceptance Criteria For This Slice

- matcher module exists and is type hinted
- unit tests for scoring and ranking pass
- integration test on 2x3 fixture passes
- no NaN/inf scores
- deterministic output verified by repeat-run test

## Future Upgrades (Post-Phase 1)

1. Side-aware edge descriptors (edge profile, curvature by side)
2. Texture/color compatibility where useful
3. Geometric constraints from estimated grid spacing
4. Global matching consistency with graph optimization
5. Final assembly solver integration
