# Mandorlo Copilot Instructions

## Development Approach

- Primary language is Python.
- Use `uv` for environment management, dependency installation, and command execution.
- Use `black` for code formatting and `ruff` for linting; configure them to run on save in your editor.

Use test-driven development for all non-trivial changes:

1. Write or update a failing test first (RED).
2. Implement the smallest change to pass (GREEN).
3. Refactor while keeping tests green (REFACTOR).

Prefer incremental commits-sized changes and keep public behavior explicit in tests.

## Testing Expectations

- Add unit tests for new logic in `mandorlo/`.
- Add or update integration tests when behavior spans modules.
- Add a regression test for every bug fix.
- Keep tests deterministic; avoid randomness unless seeded.

Run these before finishing work:

```bash
uv run pytest
uv run ruff check mandorlo tests
uv run mypy mandorlo
```

For faster iteration, run the narrowest relevant test(s) first, then the full suite.

## Code Quality

- Prefer small pure functions and explicit type hints.
- Keep type hints complete for public APIs and new/modified internal functions.
- Keep comments concise and focused on intent; avoid obvious line-by-line commentary.
- Keep module boundaries clear (`image` -> `detection` -> `segmentation` -> `features` -> `matching`).
- Do not weaken strict typing or remove tests to make CI pass.
- Update docs when behavior or interfaces change.

## Definition of Done

A task is complete when:

- Tests demonstrate intended behavior and pass.
- Linting and type checks pass.
- Edge cases introduced by the change are covered.
- Relevant docs are updated concisely.
