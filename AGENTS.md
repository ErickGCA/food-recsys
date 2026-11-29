# Food RecSys: Agent Engineering Harness

## Definition of Done

A task is **NOT complete** until every applicable item holds:

- [ ] A `fix` includes a regression test that fails before the fix and passes after it (enforced by `scripts/check_test_presence.py`).
- [ ] A `feat` includes tests covering its acceptance criteria (enforced by `scripts/check_test_presence.py`).
- [ ] All quality gates pass locally and in CI (`.github/workflows/ci.yml`).
- [ ] The final task report quotes the evidence: test name, failing output before, and passing output after.

---

This repository implements a production-inspired **Food Delivery Recommendation System** using a **Two-Tower Neural Network (PyTorch)**, **FAISS** vector search, **PostgreSQL** (catalog and metadata), **Redis** (online feature store and cache), and **FastAPI**.

All code, docstrings, comments, tests, commit messages, and documentation MUST be written in **English**.

## Core Engineering Principles

1. **Clean / Hexagonal Architecture**: Strictly respect layer boundaries (`domain` -> `application` -> `infrastructure` / `api`). See `.agents/rules/code-architecture.md`.
2. **TDD + Acceptance Criteria (AC)**: Write clear `Given / When / Then` acceptance criteria before coding, and follow Red -> Green -> Refactor. Enforced by `scripts/check_test_presence.py` and `pytest-cov` / `diff-cover`. See `.agents/rules/testing-tdd.md`.
3. **Reproducible ML**: Fix random seeds, use temporal train/validation splits, document tensor shapes inline (e.g., `# (batch_size, embedding_dim)`), and centralize hyperparameters. See `.agents/rules/ml-pytorch.md`.
4. **Stable Data Contracts**: Both the mock generator and real datasets (e.g., Instacart) MUST conform to `.agents/rules/data-contracts.md`.
5. **Backend Reliability & Security**: Enforce idempotency, row-level concurrency locks, monotonic Redis writes with graceful fallback, structured JSON logging, Prometheus metrics, API key auth, and rate limiting. See `.agents/rules/backend-reliability.md`.
6. **Didactic Clarity & Living Docs**: Keep `docs/milestones.md`, `docs/architecture.md`, and `README.md` in sync after every milestone.

## Toolchain, Hooks & Quality Gates

We use **`uv`** for Python environment and dependency management. Never install packages globally with `pip`.

Install repository Git hooks once per clone:

```bash
bash scripts/install-hooks.sh
```

Required quality gates (enforced by hooks and `.github/workflows/ci.yml`):

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=food_recsys --cov-fail-under=85
```

## Git Commit Convention

- Write short, atomic, objective commit messages in **English** using Conventional Commits (enforced by `scripts/check_commit_msg.py`, e.g., `feat(domain): add canonical entities and ports`).

## Available Project Skills

Use the skills under `.agents/skills/` for recurring workflows:
- `new-feature-tdd`: End-to-end feature workflow (AC -> failing test -> implementation -> gates).
- `train-and-eval`: Run the Two-Tower training pipeline, build the FAISS index, and record offline metrics.
- `add-dataset-adapter`: Plug a real dataset (e.g., Instacart) into the `DatasetSource` port without touching model or API code.
