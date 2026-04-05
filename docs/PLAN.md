# Plan: Jigsaw Puzzle Solver – TDD-First Python Implementation

## Executive Summary

Build a TDD-driven jigsaw puzzle solver in Python targeting a simplified MVP: single-image input, 25–50 piece puzzles, flat backgrounds, standard lighting. The approach prioritizes classical computer vision (contour detection, feature matching, constraint-based assembly) over ML, enabling fast iteration, transparent behavior, and clear failure modes.

**Key principles:**
- Write tests before code
- Compose modular pipeline (ingest → preprocess → segment → extract → match → assemble → render)
- Generate synthetic puzzles for reproducible testing
- Measure success with quantifiable metrics (detection rate, segmentation IoU, match precision, final correctness)

**Staged roadmap:**
1. **Phase 1 (MVP):** Synthetic puzzle generation + detection + segmentation + basic matching
2. **Phase 2:** Real image handling + feature-robust matching
3. **Phase 3:** Global assembly & puzzle solving
4. **Phase 4:** Visualization + CLI + output formats
5. **Phase 5:** Robustness & real-world images

---

## Assumptions & Dependencies

**In scope for MVP:**
- Single image input (one photo per puzzle solve)
- Uniform background (solid color or simple texture)
- Standard flat lighting
- Pieces touching but not heavily overlapping in input
- 25–50 pieces (regular grid-based puzzles easier to test)
- Piece edges are intact (no broken/missing edges)
- 2D layout output (x, y, rotation only)

**Out of scope (for later phases):**
- Multi-image fusion
- 3D reconstruction or perspective normalization
- Partial or damaged pieces
- Real-time streaming
- Heavy occlusion handling
- Complex lighting/shadow scenarios

**Python version:** 3.9+
**Development environment:** Local CLI + pytest, no heavy ML frameworks initially

---

## Architecture Proposal

### Module Boundaries & Interfaces

```
mandorlo/
├── mandorlo/
│   ├── __init__.py
│   ├── cli.py                 # Entry point
│   ├── config.py              # Configuration & constants
│   ├── types_.py              # Shared data types (Piece, Puzzle, etc.)
│   ├── io/
│   │   ├── loader.py          # Image I/O
│   │   └── exporter.py        # Output rendering
│   ├── image/
│   │   ├── preprocessing.py   # Resize, normalize, blur
│   │   └── background_removal.py  # Foreground/background separation
│   ├── detection/
│   │   └── piece_detector.py  # Contour → piece proposals
│   ├── segmentation/
│   │   └── piece_segmenter.py # Contour labeling, boundary extraction
│   ├── features/
│   │   ├── descriptor.py      # Contour-based features (edge histogram, shape)
│   │   └── matcher.py         # Pairwise piece comparison
│   ├── matching/
│   │   └── solver.py          # Global assembly search
│   ├── visualization/
│   │   └── renderer.py        # Visual output
│   ├── metrics/
│   │   ├── detection.py       # Detection accuracy stats
│   │   ├── segmentation.py    # IoU, boundary metrics
│   │   └── assembly.py        # Correctness, fit quality
│   └── data/
│       └── synthetic_gen.py   # Puzzle generation for testing
├── tests/
│   ├── conftest.py            # Pytest fixtures
│   ├── fixtures/              # Test images, sample puzzles
│   ├── unit/
│   │   ├── test_preprocessing.py
│   │   ├── test_detection.py
│   │   ├── test_segmentation.py
│   │   ├── test_features.py
│   │   ├── test_matching.py
│   │   └── test_solver.py
│   ├── integration/
│   │   ├── test_end_to_end.py
│   │   └── test_known_puzzles.py
│   ├── regression/
│   │   └── test_known_bugs.py
│   └── performance/
│       └── test_timing.py
├── examples/
│   └── sample_solve.py
├── pyproject.toml
├── .pre-commit-config.yaml
├── README.md
└── docs/
    ├── architecture.md
    ├── test_strategy.md
    └── metrics.md
```

### Data Flow

```
Raw Image → Preprocess → Background Removal → Detection
         → Segmentation → Feature Extraction → Contour Database

                                           ↓ Matching Engine
                                    (pairwise comparisons)
                                           ↓
                               Assembly Problem (Constraint Solver)
                                           ↓
                                      Placement Solution
                                     (x, y, rotation)
                                           ↓
                                    Visualization & Export
```

### Key Types (types_.py)

```python
# Pseudo-code for core data structures
class Piece:
    id: int
    contour: np.ndarray          # OpenCV contour points
    image_crop: np.ndarray       # RGB crop
    edge_descriptors: Dict[str, np.ndarray]  # Features per edge
    
class EdgeMatch:
    piece_a_id: int
    piece_b_id: int
    edge_a: str  # 'top', 'bottom', 'left', 'right'
    edge_b: str
    confidence: float
    
class SolvedPuzzle:
    pieces: Dict[int, Piece]
    placements: Dict[int, Placement]  # (x, y, rotation)
    edge_matches: List[EdgeMatch]     # Ground truth
    
class Placement:
    piece_id: int
    x: float
    y: float
    rotation_deg: float  # 0, 90, 180, 270
```

---

## Phased Roadmap

### Phase 1: MVP Foundation (Synthetic Puzzles Only)
**Goal:** Detect, segment, and match pieces from synthetic images.

**Deliverables:**
- Synthetic puzzle generator
- Image preprocessing
- Piece detection (contour-based)
- Piece segmentation (binary mask per piece)
- Edge feature extraction
- Pairwise matching engine
- Unit tests covering all modules
- Metrics/evaluation harness

**Dependencies:** None (fully internal)

**Estimated scope:** 2–3 weeks of focused TDD

**Success criteria:**
- Detect ≥95% of pieces in synthetic puzzles
- Segment with ≥90% IoU per piece
- Match correct edge pairs with ≥80% precision
- All modules have >80% unit test coverage

---

### Phase 2: Global Assembly & Solving
**Goal:** Assemble a valid global puzzle layout from matched pieces.

**Deliverables:**
- Constraint-based placement solver (or greedy heuristic)
- Rotation estimation per piece
- Layout validation
- Integration tests for end-to-end synthetic solve
- Regression test suite

**Dependencies:** Phase 1 complete

**Success criteria:**
- Solve synthetic 25-piece puzzles correctly ≥95%
- Solve synthetic 50-piece puzzles correctly ≥80%
- Assembly time <30s per puzzle

---

### Phase 3: Visualization & Output
**Goal:** Render solved puzzles and export results.

**Deliverables:**
- Visual assembly output (annotated image)
- JSON/CSV export of solutions
- CLI interface
- Example usage script

**Dependencies:** Phase 2 complete

**Success criteria:**
- Render multi-format output without errors
- CLI accepts image input, produces output
- Example runs successfully

---

### Phase 4: Real Image Robustness (Phase 2b)
**Goal:** Handle real-world image challenges incrementally.

**Deliverables:**
- Background removal filters
- Lighting normalization
- Real test images + baselines
- Robustness tests

**Dependencies:** Phase 1 + early Phase 2

**Success criteria:**
- Process real images without crashes
- Maintain ≥80% accuracy on controlled real images
- Document failure modes

---

### Phase 5: Advanced Features
**Goal:** Handle harder scenarios.

**Deliverables:**
- Multi-piece detection heuristics
- Perspective normalization
- Partial piece handling
- Performance optimization

**Depends on:** Everything prior

---

## Test Strategy

### Levels of Testing

**1. Unit Tests**
- Test each module in isolation with mocked/synthetic inputs
- Example: `test_preprocessing.py` → blur, resize, normalize
- Use parametrized tests for multiple input conditions
- Verify error handling (invalid inputs, edge cases)

**2. Integration Tests**
- Chain modules together on synthetic puzzles
- End-to-end: image → detection → segmentation → matching → solve
- Known-answer tests (hand-designed small puzzles)
- Measure accuracy metrics

**3. Regression Tests**
- Maintain test cases for each bug fixed
- Prevent reintroduction of issues
- Grow over time

**4. Performance Tests**
- Track timing on standard puzzle sizes
- Alert on performance regressions

**5. Dataset Tests**
- Use generated and real sample images
- Store in `tests/fixtures/`
- Baseline metrics per sample

### Synthetic Puzzle Generation Strategy

**`tests/conftest.py`** provides fixtures:
```python
@pytest.fixture
def simple_10_piece_puzzle():
    """Generates a known 10-piece puzzle, returns image + ground truth."""
    gen = SyntheticPuzzleGen(seed=42)
    return gen.create_puzzle(grid=(2, 5), piece_size=50)

@pytest.fixture
def complex_50_piece_puzzle():
    gen = SyntheticPuzzleGen(seed=43)
    return gen.create_puzzle(grid=(5, 10), piece_size=40)
```

**Benefits:**
- Reproducible (seeded randomness)
- Fast (no I/O)
- Parametrizable (size, shape, background)
- Known ground truth for metrics

### Test Coverage Targets

| Module | Coverage | Notes |
|--------|----------|-------|
| preprocessing | >85% | Edge cases: very small/large images |
| detection | >80% | False positives, fragmented contours |
| segmentation | >85% | Boundary accuracy, merging errors |
| features | >90% | Extraction consistency |
| matching | >85% | Edge cases, ambiguous matches |
| solver | >75% | NP-hard problem; focus on correctness |

### Key Test Files

- `test_preprocessing.py` – Image normalization, blur, resize
- `test_detection.py` – Contour detection, piece proposals
- `test_segmentation.py` – Labeling, boundary extraction
- `test_features.py` – Feature consistency, repeatability
- `test_matching.py` – Pairwise match ranking
- `test_solver.py` – Constraint satisfaction, rotation handling
- `test_end_to_end.py` – Full pipeline on synthetic images
- `test_known_puzzles.py` – Hand-designed reference puzzles
- `test_metrics.py` – Evaluation harness

---

## MVP Scope & Acceptance Criteria

### What's Included

1. **Synthetic puzzle generation**
   - 2x5 to 5x10 grid puzzles
   - Customizable background color, piece size
   - Seeded randomness for reproducibility

2. **Image preprocessing**
   - Resize to standard resolution
   - Normalize color (grayscale or standardize histogram)
   - Apply blur/Gaussian filtering for robustness

3. **Piece detection**
   - Binary thresholding or background subtraction
   - Contour finding (OpenCV `findContours`)
   - Filtering by area/aspect ratio

4. **Segmentation**
   - Label connected components
   - Extract boundary contours per piece
   - Validate piece size constraints

5. **Feature extraction**
   - Contour-based features: perimeter, area, curvature
   - Local edge histogram (chain code or Fourier descriptors)
   - Orientation estimation
   - Store features per piece

6. **Pairwise matching**
   - Score each possible edge-to-edge pair
   - Similarity metric: edge alignment + shape fit
   - Output ranked candidate matches

7. **No solving** (defer to Phase 2)
   - Just matching, no global layout yet

8. **Metrics**
   - Detection accuracy (true positives vs. ground truth)
   - Segmentation IoU
   - Match precision/recall
   - Latency

### What's Excluded

- Real images (Phase 4)
- Global assembly solver (Phase 2)
- Visualization (Phase 3)
- CLI (Phase 3)
- Multi-image fusion
- Perspective normalization
- 3D reconstruction
- Damaged piece handling

### Acceptance Criteria

**Phase 1 Complete When:**
1. ✅ All unit tests pass (>85% coverage per module)
2. ✅ Synthetic 25-piece detection: ≥95% recall (find all pieces)
3. ✅ Segmentation IoU: ≥90% per piece
4. ✅ Match precision: ≥80% (correct matches ≥80% of all reported matches)
5. ✅ Run time: <5s per 50-piece puzzle
6. ✅ Example: `python -m pytest tests/integration/test_end_to_end.py -v` all green
7. ✅ Code coverage report generated & >85% overall

---

## Technology Stack & Rationale

| Component | Library | Why |
|-----------|---------|-----|
| **Testing** | `pytest` | Standard, fixtures, parametrization |
| **Numerics** | `numpy` | Matrix ops, efficient |
| **Image I/O & proc** | `opencv-python` | Fast, standard, contour detection |
| **Advanced image** | `scikit-image` | Morphology, segmentation, metrics |
| **Scientific stack** | `scipy` | Optimization, linear algebra |
| **Data structures** | `dataclasses` (stdlib) | Clean, typed |
| **Visualization** | `matplotlib` + `pillow` | Lightweight, no hard deps |
| **Optimization** | `networkx` (optional, Phase 3) | Graph-based assembly |
| **Linting** | `ruff` | Fast, minimal setup |
| **Type checking** | `mypy` | Catch errors early |
| **Pre-commit** | `pre-commit` | Enforce checks before commit |
| **Config** | `tomli` / `pyyaml` (optional) | Structured settings |
| **CLI** | `click` or `argparse` (stdlib) | User-friendly interface |

**Why not ML/DL initially:**
- Slower iteration (needs labeled data, training, validation)
- Less interpretable (harder to debug failures)
- Unnecessary for simplified MVP (CV methods sufficient)
- Can add later (transfer learning, if needed)

---

## Risks & Mitigation

| Risk | Likelihood | Severity | Mitigation |
|------|-----------|----------|-----------|
| **Contour detection fails on real images** | High | High | Start with synthetic; Phase 4 adds robustness. Use multiple thresholding strategies. |
| **Feature matching ambiguous (many pieces look alike)** | Medium | Medium | Combine shape + edge + texture. Use learned features (Phase 5 ML extension). Test on realistic piece diversity. |
| **Assembly is NP-hard; solver too slow** | Medium | Low | Start greedy/heuristic; benchmark early. Limit search space (topology hints). Phase 5 can use optimization solvers. |
| **Test data insufficient** | Low | Medium | Invest in synthetic gen early. Add real samples in Phase 4. Parametrize tests widely. |
| **Piece rotation ambiguity (identical pieces at different angles)** | Low | Medium | Store rotation state. Include tests for rotation sensitivity. Phase 2 must solve rotations explicitly. |
| **OpenCV version incompatibilities** | Low | Low | Pin versions in `pyproject.toml`. Test in CI. |
| **Floating-point precision in coordinate matching** | Low | Low | Use appropriate tolerances. Test with multiple random seeds. |

---

## Recommended Tech Setup

### pyproject.toml Structure

```toml
[build-system]
requires = ["setuptools", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "mandorlo"
version = "0.1.0"
description = "Jigsaw puzzle solver with TDD"
requires-python = ">=3.9"
dependencies = [
    "numpy>=1.20",
    "opencv-python>=4.5",
    "scikit-image>=0.19",
    "scipy>=1.7",
    "Pillow>=8.0",
    "matplotlib>=3.3",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=3.0",
    "mypy>=0.950",
    "ruff>=0.1.0",
    "pre-commit>=2.15",
]
graph = [
    "networkx>=2.6",
]

[project.scripts]
mandorlo = "mandorlo.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short --strict-markers --cov=mandorlo --cov-report=term-missing"
markers = ["slow", "integration", "regression"]

[tool.ruff]
target-version = "py39"
select = ["E", "F", "W", "I", "N"]

[tool.mypy]
python_version = "3.9"
strict = true
disallow_untyped_defs = true
```

### Pre-commit Config

```yaml
repos:
  - repo: https://github.com/charliermarsh/ruff-pre-commit
    rev: v0.1.0
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.0.0
    hooks:
      - id: mypy
        additional_dependencies: [numpy, opencv-python, scikit-image, scipy]
```

---

## Prioritized Backlog

### Ready for Phase 1 (MVP)

1. **Infrastructure**
   - [ ] Create `pyproject.toml`, `.gitignore`, README
   - [ ] Set up pre-commit, pytest config
   - [ ] Create module structure

2. **Synthetic puzzle generation** (tests/unit/test_synthetic_gen.py first)
   - [ ] `SyntheticPuzzleGen` class
   - [ ] Grid-based puzzle assembly
   - [ ] Random layout, known ground truth
   - [ ] Tests for reproducibility

3. **Image preprocessing** (mandorlo/image/preprocessing.py)
   - [ ] Resize to standard res
   - [ ] Normalize color space
   - [ ] Apply blur
   - [ ] Comprehensive unit tests

4. **Background removal** (mandorlo/image/background_removal.py)
   - [ ] Thresholding strategies (Otsu, adaptive)
   - [ ] Binary mask generation
   - [ ] Unit tests

5. **Piece detection** (mandorlo/detection/piece_detector.py)
   - [ ] Contour finding
   - [ ] Area/aspect filtering
   - [ ] Return piece proposals
   - [ ] Unit tests + synthetic integration tests

6. **Segmentation** (mandorlo/segmentation/piece_segmenter.py)
   - [ ] Label connected components
   - [ ] Extract contour per piece
   - [ ] Validate piece sizes
   - [ ] Unit tests

7. **Feature extraction** (mandorlo/features/descriptor.py)
   - [ ] Contour-based features (Hu moments, solidity, etc.)
   - [ ] Edge curvature histogram
   - [ ] Rotation estimation
   - [ ] Consistency tests

8. **Matching** (mandorlo/features/matcher.py)
   - [ ] Pairwise edge comparison
   - [ ] Scoring metric (shape fit + edge alignment)
   - [ ] Rank candidates
   - [ ] Precision/recall tests

9. **Metrics** (mandorlo/metrics/)
   - [ ] Detection metrics (TP/FP/FN)
   - [ ] Segmentation IoU
   - [ ] Match ranking quality
   - [ ] Evaluation harness

10. **Integration & fixtures**
    - [ ] End-to-end test on synthetic puzzles
    - [ ] conftest.py with standard fixtures
    - [ ] Regression test template

---

### Deferred to Phase 2+

- [ ] Global puzzle assembly solver
- [ ] Rotation handling in solver
- [ ] Real image preprocessing robustness
- [ ] Visualization & rendering
- [ ] CLI interface
- [ ] Multi-image fusion
- [ ] Advanced matching (ML-based)
- [ ] Perspective correction
- [ ] Partial piece handling

---

## Definition of Done

### Per Module (e.g., Detection)

- [ ] Code written with type hints
- [ ] Docstrings on all public functions
- [ ] Unit tests pass (≥85% coverage)
- [ ] Integrated with test fixtures
- [ ] Metrics collected and logged
- [ ] Edge cases documented
- [ ] Code review approved (if team-based)
- [ ] No new warnings from ruff/mypy

### Per Phase

- [ ] All module DoDs met
- [ ] Integration tests pass
- [ ] Performance benchmarks recorded
- [ ] Docs updated (architecture, test strategy)
- [ ] Example or sample run successful
- [ ] Regression tests extend (no regressions)
- [ ] Acceptance criteria met

---

## Recommended First Implementation Step

**Phase 1a: Project Setup + Synthetic Generation (1–2 days)**

1. Initialize repository structure
2. Create `pyproject.toml`, `.pre-commit-config.yaml`
3. Write tests for `SyntheticPuzzleGen` (test-first!)
4. Implement `SyntheticPuzzleGen` class
   - Generates grid-based puzzles
   - Seeded randomness
   - Returns image + ground truth
5. Verify synthetic images reproducible & correct
6. **Success:** `pytest tests/unit/test_synthetic_gen.py -v` all green

**Next:** Once setup and synthetic gen work, move to preprocessing (Phase 1b).

---

## Architecture Diagrams (Textual)

### Component Dependency Graph

```
CLI (entry)
  ↓
Image Loader → Preprocessor → Background Remover
                                ↓
                        Piece Detector → Detector Metrics
                                ↓
                        Piece Segmenter → Segmentation Metrics
                                ↓
                        Feature Extractor → Feature DB
                                ↓
                        Matcher → Match Metrics
                                ↓
                        Solver (Phase 2)
                                ↓
                        Placement Output
                                ↓
                        Renderer → Visual Output
```

### Test Pyramid

```
                 /\
                /  \  Integration Tests (3–5 test scenarios)
               /    \
              /------\
             /        \  Unit Tests (1 per module + fixtures)
            /          \
           /____________\
           Synthetic Gen (foundation)
```

---

## Quick Reference: MVP Checklist

- [ ] Python 3.9+ environment ready
- [ ] `pyproject.toml` with deps
- [ ] `SyntheticPuzzleGen` works + tests pass
- [ ] Preprocessing module + tests (>85% coverage)
- [ ] Detection module + tests (≥95% piece recall)
- [ ] Segmentation module + tests (≥90% IoU)
- [ ] Feature extraction + tests (>90% coverage)
- [ ] Matching module + tests (≥80% precision)
- [ ] Metrics harness working
- [ ] End-to-end integration test passing
- [ ] GitHub/.gitignore set up
- [ ] README with getting started
- [ ] All pre-commit checks pass
