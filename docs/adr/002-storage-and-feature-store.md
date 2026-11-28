# ADR-002: Storage & Feature Store Strategy (Parquet + PostgreSQL + Redis + FAISS)

- **Status**: Accepted
- **Date**: 2026-11-28

## Context
A production food delivery recommendation system has four distinct data access patterns:
1. **Offline batch training**: columnar scans over thousands/millions of historical order interactions.
2. **Online vector retrieval**: sub-millisecond nearest-neighbor search over dense float32 embeddings.
3. **Online operational catalog**: durable relational storage for restaurant and user metadata.
4. **Online feature lookup & caching**: ultra-low-latency (< 5 ms) reads of user features (e.g., `avg_ticket`, `preferred_cuisine`) during `POST /recommend`.

## Decision
Separate storage by access pattern using Docker Compose for local development (`docker-compose.yml`), all hidden behind Hexagonal Ports (`typing.Protocol`):
1. **Offline Training Data**: **Apache Parquet** files (`data/raw/`, `data/processed/`).
2. **Online Vector Search**: **FAISS** index persisted under `artifacts/` and loaded in memory by FastAPI.
3. **Operational Metadata Store**: **PostgreSQL 16** accessed via `RestaurantRepository` and `UserRepository` Ports (SQLAlchemy 2.0 + `psycopg`).
4. **Online Feature Store & Cache**: **Redis 7** accessed via `FeatureStore` Port to serve low-latency user features and cache recommendation responses.

## Consequences
- **Positive**: Directly mirrors real-world large-scale RecSys infrastructure (Data Lake + Relational Catalog + Redis Feature Store + Vector Index) while keeping unit tests 100% fast and container-free via in-memory fake adapters.
- **Trade-off**: Running integration tests or the full API locally requires `docker compose up -d`.
