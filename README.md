# Food RecSys: Recommendation Systems Track (Under the Hood)

> Read this in [Portuguese (Portugues do Brasil)](README.pt-BR.md).

**Food RecSys** is the backend track for **Recommendation Systems** inside the [**Under the Hood**](https://github.com/ErickGCA/food-recsys-lab) interactive learning lab.

## What You Get as a Learner

Instead of reading static diagrams about how modern recommendation engines work, you can run, inspect, and break a complete two-stage system locally:

- **Two-Stage Retrieval + Ranking:** A PyTorch **Two-Tower Neural Network** (with In-Batch Softmax, L2 normalization, and Google **LogQ popularity correction**) paired with **FAISS** vector search, multi-source candidate generation (Two-Tower + Personal History), and a Stage-2 **Cross-Feature MLP Ranker**.
- **Real Infrastructure Loop:** **PostgreSQL 16** (catalog, orders, Alembic migrations), **Redis 7** (version-safe online feature store with Lua monotonicity, graceful fallback, and Redis Streams async ingestion with a Dead Letter Queue), and **FastAPI** with Prometheus metrics.
- **Inspection & Learning Endpoints:** Inspect every stage of the recommendation funnel (`POST /inspect/funnel`), scrub through 2D PCA embeddings across training epochs (`GET /inspect/epochs`), compare LogQ ON vs. OFF (`GET /inspect/logq-ab`), evict Redis cache entries live (`DELETE /cache/users/{user_id}`), and trigger real-time feature updates via idempotent orders (`POST /orders`).

Use the interactive React frontend in [**`food-recsys-lab`**](https://github.com/ErickGCA/food-recsys-lab) to explore these endpoints visually with guided learning tracks, Funnel X-Ray, 2D Embedding Space, Training Time Machine, and LogQ A/B experiments.

![Under the Hood - Funnel X-Ray](https://raw.githubusercontent.com/ErickGCA/food-recsys-lab/main/docs/assets/funnel-playground.png)

---

## Documentation Map

- [**Technical Design Write-Up (`docs/design.md`)**](docs/design.md): Decision-by-decision architecture guide (problem, choice, alternatives rejected, cost, measured results, Mermaid diagrams, and limitations).
- [**Architecture Decision Records (`docs/adr/`)**](docs/adr/): Seven ADRs covering Two-Tower + FAISS, Storage/Redis, Stage-2 Ranking, Order Feedback, Production Ingestion, Redis Streams, and Anti-Leakage ML Rigor.
- [**Experiment Log (`docs/milestones.md`)**](docs/milestones.md): Chronological record of all 13 stages and offline benchmarks.
- [**Dataset Mapping Note (`docs/dataset-mapping.md`)**](docs/dataset-mapping.md): How Instacart grocery data maps onto the restaurant domain and what that limits.
- [**Hub Frontend Repository (`food-recsys-lab`)**](https://github.com/ErickGCA/food-recsys-lab): Interactive visual lab and guided lessons.

---

## Quickstart

### 1. Install dependencies (with `uv`)

```bash
uv sync
```

Install the repository Git hooks once per clone:

```bash
bash scripts/install-hooks.sh
```

### 2. Zero-infra local run (fastest way to start)

```bash
# Train Two-Tower + Stage-2 Ranker and export artifacts/
uv run python -m food_recsys.cli

# Launch the FastAPI backend
uv run uvicorn food_recsys.api.main:app --reload
```

- **Swagger UI:** `http://localhost:8000/docs`
- **Prometheus Metrics:** `http://localhost:8000/metrics`
- **Visual Learning Lab:** Run [`food-recsys-lab`](https://github.com/ErickGCA/food-recsys-lab) on `http://localhost:5173` pointed at `http://localhost:8000`.

### 3. Full stack with PostgreSQL 16 + Redis 7 (Podman / Docker)

Copy `.env.example` to `.env` (uses ports `5433` for Postgres and `6380` for Redis):

```bash
cp .env.example .env

# Option A: Docker Compose
docker compose up -d

# Option B: Podman
podman run -d --name food-recsys-postgres -e POSTGRES_USER=recsys -e POSTGRES_PASSWORD=recsys -e POSTGRES_DB=food_recsys -p 5433:5432 docker.io/library/postgres:16-alpine
podman run -d --name food-recsys-redis -p 6380:6379 docker.io/library/redis:7-alpine redis-server --appendonly yes
```

Run Alembic migrations, train, seed PostgreSQL + Redis, and launch the API against real infrastructure:

```bash
uv run alembic upgrade head
uv run python -m food_recsys.cli --seed-infra
USE_EXTERNAL_INFRA=1 uv run uvicorn food_recsys.api.main:app --reload
```

### 4. Plugging in the Real Instacart Dataset

Download the official Instacart CSVs from the public HuggingFace mirror (`attik/Instacart-Market-Basket-Analysis`, no login required):

```bash
mkdir -p data/raw/instacart
for f in departments.csv products.csv order_products__prior.csv order_products__train.csv orders.csv; do
  curl -sL "https://huggingface.co/datasets/attik/Instacart-Market-Basket-Analysis/resolve/main/$f" -o "data/raw/instacart/$f"
done
```

Train on Instacart data, seed Postgres + Redis, and run the API:

```bash
uv run python -m food_recsys.cli --dataset instacart --data-dir data/raw/instacart --seed-infra
DATASET_SOURCE=instacart USE_EXTERNAL_INFRA=1 uv run uvicorn food_recsys.api.main:app --reload
```

### 5. Async Order Worker (Redis Streams + DLQ)

```bash
uv run python -m food_recsys.worker          # continuous loop
uv run python -m food_recsys.worker --once   # drain one batch and exit
```

### Key API Endpoints

- `GET /health` and `GET /metrics`: Health check and Prometheus telemetry.
- `GET /users` and `GET /embeddings`: Live-hydrated sample users and 2D PCA catalog embeddings.
- `POST /recommend`: Two-stage recommendation (Two-Tower + FAISS + Personal History + Stage-2 Ranker + optional MMR diversity).
- `POST /inspect/funnel`: Funnel X-Ray (Stage-1 vs. Stage-2 rank deltas, closed-hour filter count, 6 cross-feature attributions, Redis HIT/MISS).
- `GET /inspect/epochs`: Training Time Machine (2D PCA snapshots and metrics across epochs `0 -> 12`).
- `GET /inspect/logq-ab`: LogQ Popularity Bias A/B comparison (Recall@K, NDCG@K, catalog coverage, popularity concentration).
- `DELETE /cache/users/{user_id}`: Evict a user's Redis cache entry to observe cache miss vs. hit latency (requires `X-API-Key`).
- `POST /orders`: Idempotent sync order ingestion (requires `X-API-Key` + `Idempotency-Key`).
- `POST /ingest/orders` & `POST /ingest/orders/async`: Batch and async Redis Streams ingestion.

---

## How This Project Is Built

This repository is built with an **AI-first engineering workflow**:

- **Agents implement; the maintainer owns architecture, ADRs, and review.** Every feature and bug fix is driven by clear specifications, Acceptance Criteria, and Architectural Decision Records.
- **The harness is part of the teaching material.** Inspect [`AGENTS.md`](AGENTS.md), [`.agents/rules/`](.agents/rules/), [`.agents/skills/`](.agents/skills/), `scripts/check_test_presence.py`, `scripts/check_commit_msg.py`, and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) to see how hexagonal boundaries, TDD, anti-leakage ML discipline, and automated quality gates are enforced in practice.

## Quality Gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=food_recsys --cov-fail-under=85
```

## License

- **Code:** [MIT License](LICENSE)
- **Educational content & documentation:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
