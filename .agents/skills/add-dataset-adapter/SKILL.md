---
name: add-dataset-adapter
description: Procedure to plug a real food dataset (e.g., Instacart, Yelp, Food.com) into the DatasetSource port without modifying model, FAISS, or FastAPI code.
---

# Add Dataset Adapter Workflow

Use this skill when replacing or augmenting the mock food generator with a real dataset.

## Steps

1. **Inspect Raw Schema**:
   - Place raw files in `data/raw/<dataset_name>/` (gitignored).
   - Map raw columns to the canonical `User`, `Restaurant`, and `Interaction` schemas in `.agents/rules/data-contracts.md`.
2. **Write Contract Tests First (TDD)**:
   - Create `tests/integration/test_<dataset_name>_adapter.py` asserting that the adapter implements the `DatasetSource` `Protocol`, produces valid Pydantic entities, and has valid temporal timestamps.
3. **Implement Adapter**:
   - Create `src/food_recsys/infrastructure/data/<dataset_name>_adapter.py` implementing `DatasetSource`.
   - Save normalized tables to `data/processed/<dataset_name>/` in Parquet format.
4. **Verify Plug-and-Play Compatibility**:
   - Run the existing training and evaluation pipeline pointing to the new adapter without editing `domain/`, `application/`, or `api/`.
   - Run all quality gates (`ruff`, `mypy`, `pytest`).
