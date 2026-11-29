# Contributing to Food RecSys

Thank you for your interest in contributing to **Food RecSys** (the Recommendation Systems backend track of **Under the Hood**).

## Development Setup

1. Install Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).
2. Install project dependencies:
   ```bash
   uv sync
   ```
3. Install the repository Git hooks once per clone:
   ```bash
   bash scripts/install-hooks.sh
   ```
4. Copy `.env.example` to `.env` if you plan to run PostgreSQL 16 + Redis 7 via Docker Compose or Podman.

## Definition of Done

Every pull request must satisfy all applicable items:

- A `fix` includes a regression test that fails before the fix and passes after it (enforced by `scripts/check_test_presence.py`).
- A `feat` includes tests covering its `Given / When / Then` acceptance criteria (enforced by `scripts/check_test_presence.py`).
- Hexagonal architecture boundaries (`domain` -> `application` -> `infrastructure` / `api`) are preserved.
- All code, comments, tests, commit messages, and documentation are in English (except `README.pt-BR.md`).
- Commits follow Conventional Commits (`feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore`, `ci`, `build`).
- All quality gates pass locally and in CI.

## Quality Gates

Run all gates before opening a pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=food_recsys --cov-fail-under=85
```

## Proposing Changes

- For bugs, open a **Bug Report** issue with reproduction steps and expected behavior.
- For new educational experiments, inspection endpoints, or learning tracks, open a **Lesson Proposal** issue before writing code so we can align on the contract and scope.
