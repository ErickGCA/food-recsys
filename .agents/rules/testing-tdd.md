---
description: Pragmatic TDD workflow, Acceptance Criteria (AC) format, and ML sanity check requirements.
---

# Testing & TDD Rules

## 1. Acceptance Criteria (AC) First

Before implementing any feature or endpoint, define explicit Acceptance Criteria in `Given / When / Then` format:
- **Given** a known precondition (e.g., seeded dataset, trained index, user history)
- **When** an action is triggered (e.g., `POST /recommend`, `index.search(...)`)
- **Then** an observable, testable outcome holds

## 2. Pragmatic TDD (Red -> Green -> Refactor)

Apply strict TDD to all deterministic components:
- Domain entities and validation rules
- Data adapters and feature preprocessing
- Tensor shape invariants
- FAISS index add/search/save/load behavior
- PostgreSQL repository & Redis feature store adapters (tested with fakes in `unit/` and real containers in `integration/`)
- FastAPI endpoints (using `httpx` / FastAPI `TestClient`)

## 3. Mandatory ML Sanity Checks

Because neural networks are stochastic, every training/model milestone MUST include automated ML tests:
1. **Shape Test**: Forward pass returns exact expected shapes `(batch_size, embedding_dim)`.
2. **L2 Normalization Test**: Output embeddings from both towers have unit L2 norm (`||v||_2 ≈ 1.0`) so inner product equals cosine similarity in FAISS.
3. **Overfit / Learning Test**: On a tiny seeded synthetic batch, training loss strictly decreases after a few gradient steps (proves gradients flow properly).
4. **Beat-Random Baseline Test**: On a deterministic validation split, the trained Two-Tower model achieves higher `Recall@K` than a random recommender.

## 4. Test Organization

```text
tests/
├── unit/         # Fast, isolated tests (domain, preprocessing, model shapes, FAISS)
├── integration/  # SQLite adapters, FastAPI endpoints, end-to-end mini pipeline
└── ml/           # Learning sanity checks and offline metric regression tests
```
