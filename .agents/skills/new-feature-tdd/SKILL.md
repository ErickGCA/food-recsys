---
name: new-feature-tdd
description: Step-by-step workflow to build a new feature or endpoint using Acceptance Criteria (Given/When/Then), TDD (Red -> Green -> Refactor), Clean Architecture boundaries, and mandatory quality gates.
---

# New Feature TDD Workflow

Use this skill whenever adding a new domain concept, service, adapter, or FastAPI endpoint.

## Steps

1. **Define Acceptance Criteria (AC)**:
   - Write 2-4 concrete `Given / When / Then` scenarios covering the happy path and key edge cases (e.g., cold-start user, unknown restaurant ID, invalid payload).
2. **Verify Architecture Boundaries**:
   - Place pure entities and `Protocol` Ports in `src/food_recsys/domain/`.
   - Place orchestration logic in `src/food_recsys/application/`.
   - Place concrete PyTorch/FAISS/SQLite/Dataset implementations in `src/food_recsys/infrastructure/`.
   - Place HTTP schemas and route wiring in `src/food_recsys/api/`.
3. **RED — Write Failing Tests First**:
   - Add unit tests under `tests/unit/` (and API/DB tests under `tests/integration/`).
   - Run `uv run pytest` and confirm the new tests fail for the expected reason.
4. **GREEN — Implement Minimal Clean Code**:
   - Implement the feature with strict type annotations and inline tensor shape comments where applicable.
   - Run `uv run pytest` until all tests pass.
5. **REFACTOR & QUALITY GATES**:
   - Simplify without breaking tests, then run all mandatory gates:
     ```bash
     uv run ruff check .
     uv run ruff format --check .
     uv run mypy src tests
     uv run pytest
     ```
