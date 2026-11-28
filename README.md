# Food RecSys — Two-Tower Neural Network + FAISS + FastAPI

A production-inspired **Food Delivery Recommendation System** designed around Clean/Hexagonal Architecture, PyTorch Two-Tower retrieval, FAISS vector search, and FastAPI.

## Architecture Overview

- **Offline Pipeline**: Dataset Adapter (Mock -> Instacart/Yelp) -> Temporal Split & Feature Encoding -> Two-Tower PyTorch Model -> L2-Normalized Item Embeddings -> FAISS Index.
- **Online Serving**: FastAPI (`POST /recommend`) -> Redis Online Feature Store -> User Tower Embedding (User + Meal Time Context) -> FAISS Top-K Nearest Neighbor Search -> PostgreSQL Metadata Enrichment.

See [docs/architecture.md](docs/architecture.md) and [docs/adr/](docs/adr/) for full architectural rationale.

## Quickstart (with `uv` & Docker/Podman)

```bash
docker compose up -d   # or: podman compose up -d
uv sync
uv run pytest
uv run ruff check .
uv run mypy src tests
```
