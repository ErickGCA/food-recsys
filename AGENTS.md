# Food RecSys — Agent Engineering Harness

This repository implements a production-inspired **Food Delivery Recommendation System** using a **Two-Tower Neural Network (PyTorch)**, **FAISS** vector search, **PostgreSQL** (catalog & metadata), **Redis** (online feature store & cache), and **FastAPI**.

All code, docstrings, comments, tests, commit messages, and documentation MUST be written in **English**.

## Core Engineering Principles

1. **Clean / Hexagonal Architecture**: Strictly respect layer boundaries (`domain` -> `application` -> `infrastructure` / `api`). See `.agents/rules/code-architecture.md`.
2. **TDD + Acceptance Criteria (AC)**: Write clear `Given / When / Then` acceptance criteria before coding, and follow Red -> Green -> Refactor for deterministic logic and ML sanity checks. See `.agents/rules/testing-tdd.md`.
3. **Reproducible ML**: Fix random seeds, use temporal train/validation splits, document tensor shapes inline (e.g., `# (batch_size, embedding_dim)`), and centralize hyperparameters. See `.agents/rules/ml-pytorch.md`.
4. **Stable Data Contracts**: Both the mock generator and future real datasets (e.g., Instacart, Yelp) MUST conform to the schemas in `.agents/rules/data-contracts.md`.
5. **Backend Reliability & Security**: Enforce idempotency, row-level concurrency locks, monotonic Redis writes with graceful fallback, structured JSON logging, Prometheus metrics, API key auth, and rate limiting. See `.agents/rules/backend-reliability.md`.
6. **Didactic Clarity & Living Docs**: Document ML/RecSys intuition concisely in docstrings or ADRs, and keep `docs/milestones.md`, `docs/architecture.md`, and `README.md` in sync after every milestone.

## Toolchain & Quality Gates

We use **`uv`** for Python environment and dependency management. Never install packages globally with `pip`.

A task is **NOT complete** until all quality gates pass:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

## Git Commit Convention

- Write short, atomic, objective commit messages in **English** using Conventional Commits (e.g., `feat(domain): add canonical entities and ports`).
- Do **NOT** include AI attribution or `Co-Authored-By` trailers.

## Available Project Skills

Use the skills under `.agents/skills/` for recurring workflows:
- `new-feature-tdd`: End-to-end feature workflow (AC -> failing test -> implementation -> gates).
- `train-and-eval`: Run the Two-Tower training pipeline, build the FAISS index, and record offline metrics.
- `add-dataset-adapter`: Plug a real dataset (e.g., Instacart) into the `DatasetSource` port without touching model or API code.
