# Food RecSys — Two-Tower Neural Network + FAISS + FastAPI

A production-inspired **Food Delivery Recommendation System** built with Clean/Hexagonal Architecture, a custom **Two-Tower Neural Network (PyTorch)**, **FAISS** vector search, **PostgreSQL 16**, **Redis 7**, and **FastAPI**.

## Architecture Overview

- **Offline Pipeline**: `DatasetSource` (`MockFoodDataset` or `InstacartDatasetAdapter`) → Temporal Train/Val Split & Cyclical Time Encoding → Two-Tower PyTorch Model (In-Batch Softmax Loss + L2 Normalization) → FAISS `IndexFlatIP` + Parquet / PostgreSQL / Redis.
- **Online Serving**: FastAPI (`POST /recommend`) → Redis Online Feature Store (cache-aside) → User Tower (1 forward pass) → FAISS Top-K retrieval → Open-hour business post-filter → PostgreSQL catalog enrichment.

See [docs/architecture.md](docs/architecture.md), [docs/milestones.md](docs/milestones.md), [docs/roadmap.md](docs/roadmap.md), and [docs/adr/](docs/adr/) for detailed design decisions, experiment history, and upcoming learning-lab phases.

---

## Quickstart

### 1. Install dependencies (with `uv`)

```bash
uv sync
```

### 2. Zero-infra local demo (fastest way to run)

```bash
# Train Two-Tower and export artifacts/
uv run python -m food_recsys.cli

# Launch FastAPI + interactive 2D PCA demo UI
uv run uvicorn food_recsys.api.main:app --reload
```

Open in your browser:
- **Interactive Demo + 2D Embedding Map**: `http://localhost:8000/`
- **Swagger UI**: `http://localhost:8000/docs`

### 3. Full stack with PostgreSQL 16 + Redis 7 (Podman / Docker)

Copy `.env.example` to `.env` (uses ports `5433` for Postgres and `6380` for Redis):

```bash
cp .env.example .env

# Option A: Docker Compose
docker compose up -d

# Option B: Podman (if containers already exist after reboot: `podman start food-recsys-postgres food-recsys-redis`)
podman run -d --name food-recsys-postgres -e POSTGRES_USER=recsys -e POSTGRES_PASSWORD=recsys -e POSTGRES_DB=food_recsys -p 5433:5432 docker.io/library/postgres:16-alpine
podman run -d --name food-recsys-redis -p 6380:6379 docker.io/library/redis:7-alpine redis-server --appendonly yes
```

Run Alembic migrations, train, populate PostgreSQL + Redis, and run the API against real infrastructure:

```bash
uv run alembic upgrade head
uv run python -m food_recsys.cli --seed-infra
USE_EXTERNAL_INFRA=1 uv run uvicorn food_recsys.api.main:app --reload
```

Inspect live data inside the containers:

```bash
# PostgreSQL shell
podman exec -it food-recsys-postgres psql -U recsys -d food_recsys

# Redis CLI
podman exec -it food-recsys-redis redis-cli
```

### 4. Plugging in the Real Instacart Dataset

Download the official Instacart CSVs from the public HuggingFace mirror (`attik/Instacart-Market-Basket-Analysis`, no login required):

```bash
mkdir -p data/raw/instacart
for f in departments.csv products.csv order_products__train.csv orders.csv; do
  curl -sL "https://huggingface.co/datasets/attik/Instacart-Market-Basket-Analysis/resolve/main/$f" -o "data/raw/instacart/$f"
done
```

Train Two-Tower on real Instacart data, export Parquet tables, seed Postgres + Redis, and launch the visual UI:

```bash
uv run python -m food_recsys.cli --dataset instacart --data-dir data/raw/instacart --seed-infra
DATASET_SOURCE=instacart USE_EXTERNAL_INFRA=1 uv run uvicorn food_recsys.api.main:app --reload
```

### 5. Async Order Worker (Redis Streams + DLQ) & Observability

```bash
# Consume async orders from Redis Streams (`POST /ingest/orders/async`)
uv run python -m food_recsys.worker          # continuous loop
uv run python -m food_recsys.worker --once   # drain one batch and exit
```

Key endpoints:
- `GET /` — Interactive Learning Lab UI (Funnel X-Ray, 2D PCA map + live User Tower vector, MMR Diversity controls, Redis Cache Lab)
- `GET /docs` — Swagger UI
- `GET /metrics` — Prometheus metrics
- `POST /recommend` — Two-stage recommendation (Two-Tower + FAISS + Stage-2 Ranker + optional MMR diversity)
- `POST /inspect/funnel` — Funnel X-Ray (Stage-1 vs. Stage-2 deltas, closed-hour filter count, 6 cross-features, Redis HIT/MISS)
- `GET /inspect/epochs` — Training Time Machine (2D PCA embedding snapshots & metrics across epochs `0 -> 12`)
- `GET /inspect/logq-ab` — LogQ Popularity Bias A/B comparison (Recall@K, NDCG@K, catalog coverage, popularity concentration)
- `DELETE /cache/users/{user_id}` — Evict a user's Redis cache entry to observe cache miss vs. hit latency (requires `X-API-Key`)
- `POST /orders` — Idempotent sync order ingestion (requires `X-API-Key` + `Idempotency-Key`)
- `POST /ingest/orders` & `POST /ingest/orders/async` — Batch and async Redis Streams ingestion

---

## Quality Gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```
