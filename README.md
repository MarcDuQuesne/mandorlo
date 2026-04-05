# Mandorlo: Jigsaw Puzzle Solver

A Python-based jigsaw puzzle solver using test-driven development and classical computer vision techniques.

## Project Status

**Phase 1 (MVP):** In development – Synthetic puzzle generation + detection + segmentation + matching

## Overview

Mandorlo automatically solves jigsaw puzzles from images. The system detects puzzle pieces, extracts their features, matches adjacent pieces, and assembles them into a complete layout.

**Key features:**
- Classical computer vision approach (no ML initially)
- Test-driven development methodology
- Modular, composable architecture
- Reproducible synthetic test data
- Detailed metrics and evaluation harness

## Requirements

- Python 3.10+
- Dependencies: numpy, opencv-python, scikit-image, scipy, Pillow, matplotlib
- Dev dependencies: pytest, mypy, ruff, pre-commit

## Quick Start

### Installation with `uv`

```bash
# Clone the repository
cd mandorlo

# Create virtual environment and install (uv handles this)
uv sync

# Verify installation
python -c "import mandorlo; print(mandorlo.__version__)"
```

### Run Tests

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=mandorlo --cov-report=html

# Run specific test file
uv run pytest tests/unit/test_synthetic_gen.py -v

# Run only unit tests
uv run pytest tests/unit/ -v
```

### Run Linting & Type Checking

```bash
# Run ruff
uv run ruff check mandorlo tests

# Run mypy
uv run mypy mandorlo

# Format code
uv run ruff format mandorlo tests

# Fix issues automatically
uv run ruff check --fix mandorlo tests
```

## Project Structure

```
mandorlo/
├── mandorlo/                # Source code
│   ├── __init__.py
│   ├── cli.py              # CLI entry point
│   ├── config.py           # Configuration constants
│   ├── types_.py           # Core data structures (Piece, SolvedPuzzle, etc.)
│   ├── io/                 # Image loading & export
│   ├── image/              # Preprocessing & background removal
│   ├── detection/          # Piece detection (contours)
│   ├── segmentation/       # Piece segmentation & boundary
│   ├── features/           # Descriptors & matchers
│   ├── matching/           # Assembly solver
│   ├── visualization/      # Rendering & output
│   ├── metrics/            # Evaluation metrics
│   └── data/               # Synthetic puzzle generation
├── tests/                  # Test suite
│   ├── conftest.py        # Pytest fixtures
│   ├── unit/              # Unit tests
│   ├── integration/       # End-to-end tests
│   ├── regression/        # Regression tests
│   ├── performance/       # Performance benchmarks
│   └── fixtures/          # Test images & data
├── docs/                   # Documentation
├── examples/               # Example scripts
├── pyproject.toml         # Project config (uv-compatible)
├── .gitignore
└── README.md
```

## Development Workflow

### Before Committing

```bash
# Format code
uv run ruff format .

# Check linting
uv run ruff check --fix .

# Type check
uv run mypy mandorlo

# Run tests
uv run pytest tests/ -v
```

### Phase 1 Checklist

See [docs/PLAN.md](docs/PLAN.md) for the full development roadmap.

- [ ] Python 3.10+ environment ready
- [ ] `uv sync` installs all dependencies
- [ ] `SyntheticPuzzleGen` implemented & tested
- [ ] Preprocessing module (>85% coverage)
- [ ] Detection module (≥95% piece recall)
- [ ] Segmentation module (≥90% IoU)
- [ ] Feature extraction (>90% coverage)
- [ ] Matching module (≥80% precision)
- [ ] End-to-end integration tests passing
- [ ] All linting & type checks passing

## Key Concepts

### Modular Pipeline

```
Image → Preprocess → Background Removal → Detection
     → Segmentation → Feature Extraction → Matching
     → Assignment → Solver → Visualization
```

### Test-First Development

- Unit tests written before implementation
- Synthetic puzzle fixtures for reproducibility
- Integration tests on synthetic data
- Metrics collected per module
- Coverage targets: >85% per module

### Classical CV Approach

- Contour-based piece detection
- Shape descriptors (Hu moments, curvature histograms)
- Pairwise edge matching
- Constraint-based assembly
- No deep learning in MVP

## Documentation

- [Architecture & Design](docs/PLAN.md) – Detailed architecture, phases, and roadmap
- [Test Strategy](docs/PLAN.md#test-strategy) – Testing methodology
- [Metrics](docs/PLAN.md#technology-stack--rationale) – Evaluation criteria

## Contributing

All work follows test-driven development. Before implementing a feature:

1. Write tests (unit + integration)
2. Implement the feature
3. Verify >85% test coverage
4. Pass all linting: `ruff check`, `mypy`, `pytest`
5. Commit with clear message

## License

MIT

## Roadmap

**Phase 1 (MVP):** Synthetic puzzles, detection, segmentation, matching
**Phase 2:** Global assembly solver
**Phase 3:** Visualization & CLI
**Phase 4:** Real-world robustness
**Phase 5:** Advanced features (multi-image, perspective, ML extensions)

---

For full details, see [docs/PLAN.md](docs/PLAN.md).
