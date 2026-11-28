# Project Evolution & Experiment Log

This document records every engineering and ML milestone of `food-recsys`, including offline metrics and architectural upgrades.

| Stage | Milestone | Key Engineering / ML Additions | Measured Results |
| :--- | :--- | :--- | :--- |
| **0** | AI-First Harness | `AGENTS.md`, `.agents/rules/`, `.agents/skills/`, `uv`, `ruff`, `mypy --strict`, `pytest`, ADRs | All quality gates automated |
| **1** | Domain & Mock Data | Pure Hexagonal `domain/` (`User`, `Restaurant`, `Interaction`, `Protocol` Ports) + deterministic `MockFoodDataset` | 16 unit tests green |
| **2** | Two-Tower + FAISS | Cyclical time encoding (`sin`/`cos`), L2-normalized `UserTower` & `ItemTower`, In-Batch Softmax Loss, `FaissVectorIndex` | Mock `Recall@10=19.75%` vs random `7.50%` |
| **3** | Infra & FastAPI | PostgreSQL 16 + Redis 7 (Podman/Docker), `RecommendService` (cache-aside), `POST /recommend`, interactive 2D PCA demo UI | 30 tests green; 6 distinct learned clusters |
| **4** | Business Post-Filter | `Restaurant.is_open_at(hour)` (including overnight spans), FAISS over-fetching, late-night mock fix (eliminating OOD gap) | Mock `Recall@10` jumped `19.75% -> 24.67%` |
| **5** | Real Instacart + LogQ | `InstacartDatasetAdapter` (chunked CSV reader + Parquet export), multi-order `prior.csv`, Google **LogQ popularity correction** | Instacart `Recall@10`: `4.29%` (1-order) → `36.35%` (multi-order) → **`49.68%`** (+LogQ) |
| **6** | Stage-2 Ranking & Latency | `CandidateRanker` Port, `CrossFeatureRanker` (6-feature PyTorch MLP), Popularity Baseline, per-stage `timings_ms` | **`Recall@10=56.17%`**, **`NDCG@10=0.3107`** (vs Popularity `22.28%`); total latency **`22.9 ms`** |
| **7** | Write Loop & Alembic | Alembic migrations (`users`, `restaurants`, `orders`), `OrderService`, `POST /orders` with live Postgres + Redis feature refresh | Full online read/write loop closed |
| **8** | Production Ingestion & Reliability | Strict `Idempotency-Key` (`400`/`200` replay), `SELECT ... FOR UPDATE` + O(1) user aggregates (`Alembic 0002`), versioned Redis Lua + graceful fallback, JSON logs + `X-Request-ID`, Prometheus `/metrics`, `X-API-Key`, rate limit (`429`), batch `POST /ingest/orders`, Redis Streams async `POST /ingest/orders/async` + worker + DLQ (`orders:dlq`) | 41 tests green (10-thread concurrency, Redis outage, DLQ verified live) |
| **9** | Learning Lab — Phase 1 (Funnel X-Ray) | `CrossFeatureRanker.explain_candidate`, `RecommendService.inspect_funnel`, `POST /inspect/funnel` with Stage-1 vs Stage-2 rank deltas and 6 cross-feature attributions | 42 tests green; `ruff` + `mypy --strict` clean |
| **10** | Learning Lab — Funnel UI + Phase 3 (MMR & Cache Lab) | Pure `apply_mmr_reranking` (`diversity_lambda` + `max_per_category`), `FeatureStore.delete_user_features` + `DELETE /cache/users/{user_id}`, `cache_hit` telemetry, interactive Funnel X-Ray & MMR UI | 48 tests green; live Redis HIT/MISS + category bubble control |
| **11** | Learning Lab — Phase 2 (Time Machine) & LogQ A/B | Shared-PCA `EpochSnapshot` capture (`0, 1, 3, 6, 12`) + `GET /inspect/epochs` + animated Epoch Scrubber; `run_logq_ab_comparison` + `GET /inspect/logq-ab` + side-by-side LogQ A/B UI | 51 tests green; Instacart LogQ ON `Recall@10=49.68%` vs OFF `36.35%` (**+13.33 pp**) |
