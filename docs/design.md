# Technical Design: Food RecSys

This design write-up documents the core architectural and ML decisions behind `food-recsys`, the Recommendation Systems backend track of **Under the Hood**. Each section states the problem, the chosen approach, rejected alternatives, operational cost, and measured results, linking to the corresponding Architecture Decision Record (ADR) for deeper context.

---

## System Diagrams

### 1. Offline Training & Export Pipeline

```mermaid
flowchart LR
    DS["DatasetSource (Mock or Instacart)"] --> SPLIT["Chronological 3-Way Split (60 / 20 / 20)"]
    SPLIT --> PROF["Leak-Free User Profiles (Train Only)"]
    PROF --> TT["Two-Tower PyTorch Trainer (In-Batch Softmax + LogQ)"]
    TT --> EMB["L2-Normalized Item Embeddings"]
    EMB --> FAISS["FAISS IndexFlatIP"]
    TT --> OOF["Out-of-Fold Stage-1 Candidates (Val Split)"]
    OOF --> S2["Stage-2 Cross-Feature MLP Ranker"]
    TT --> EVAL["Multi-Seed Evaluation (Test Split + Baselines)"]
    S2 --> EVAL
    FAISS --> ART["artifacts/ (two_tower.pt, ranker.pt, encoder.json, snapshots)"]
```

### 2. Online Recommendation Request Path

```mermaid
sequenceDiagram
    participant Client as Client / Learning Lab
    participant API as FastAPI (POST /recommend)
    participant Redis as Redis FeatureStore
    participant PG as PostgreSQL
    participant TT as User Tower (PyTorch)
    participant FAISS as FAISS IndexFlatIP
    participant S2 as Stage-2 MLP + MMR

    Client->>API: POST /recommend (user_id, hour, day, top_k, diversity)
    API->>Redis: get_user_features(user_id)
    alt Cache Miss or Redis Error
        API->>PG: get_by_id(user_id)
        API-->>Redis: set_user_features(user) (best effort)
    end
    API->>TT: encode_user_vector(user, sin/cos hour, sin/cos day)
    API->>FAISS: search(user_vec, overfetch_k)
    API->>PG: list_by_user(user_id) (Personal History source)
    API->>PG: get_by_ids(candidate_ids)
    API->>API: Business post-filter (Restaurant.is_open_at(hour))
    API->>S2: CrossFeatureRanker.rank + apply_mmr_reranking
    API-->>Client: Ranked recommendations + stage timings_ms
```

### 3. Order Ingestion Flow (Sync & Async)

```mermaid
flowchart LR
    SYNC["POST /orders (X-API-Key + Idempotency-Key)"] --> LOCK["PostgreSQL TX: SELECT ... FOR UPDATE + Idempotency Check"]
    LOCK --> AGG["O(1) User Aggregate Update (order_count, total_spend, avg_ticket, version)"]
    AGG --> LUA["Redis Versioned Lua Write (Monotonic version guard)"]

    ASYNC["POST /ingest/orders/async"] --> STREAM["Redis Stream (orders:stream)"]
    STREAM --> WORKER["Background Worker (Consumer Group)"]
    WORKER --> LOCK
    WORKER -- "Poison / Unrecoverable" --> DLQ["Redis Dead Letter Queue (orders:dlq)"]
```

---

## Architecture & ML Decisions

### 1. Two-Tower Retrieval Instead of Matrix Factorization or a Single Ranking Model

- **ADR:** [ADR 001: Two-Tower + FAISS](adr/001-two-tower-faiss.md)
- **Problem:** Scoring every item in a catalog with a single joint model does not scale to low-latency serving, while pure matrix factorization cannot incorporate contextual features (meal hour, day of week, user ticket, restaurant price tier) or generalize to cold-start users.
- **Choice:** Separate `UserTower` and `ItemTower` neural encoders projecting into a shared L2-normalized embedding space, with item vectors precomputed offline and indexed in FAISS.
- **Rejected Alternatives:** Pure collaborative filtering / matrix factorization (weak cold-start and no cyclical time context); single monolithic ranking model over all items (linear serving latency in catalog size).
- **Cost:** Cannot model fine-grained user-item cross features at retrieval time (deferred to Stage 2), and requires keeping item index refreshes synchronized with model checkpoints.
- **Measured Result:** On the 1k-item Instacart benchmark (`788 users x 996 items x 60k interactions`, 3 seeds), Stage-1 Two-Tower retrieval achieves `9.98% ± 0.19%` Filtered Discovery Recall@10 (10x Random `1.00%`) and `15.12% ± 2.89%` True Zero-History Cold-Start Recall@10 on the 300-item slice.

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm whether to expand on why Two-Tower was chosen specifically as a teaching vehicle for modern industrial retrieval stacks (YouTube, DoorDash, Uber Eats).

---

### 2. In-Batch Softmax Loss and L2 Normalization

- **ADR:** [ADR 001: Two-Tower + FAISS](adr/001-two-tower-faiss.md)
- **Problem:** Computing a full softmax over the entire item catalog on every training step is expensive, and unbounded dot products let vector norms dominate similarity.
- **Choice:** Treat other positive items in the same mini-batch as sampled negatives (In-Batch Softmax Loss) and apply L2 normalization to both tower outputs so inner product equals cosine similarity.
- **Rejected Alternatives:** Full catalog softmax (expensive at scale); pairwise BPR/triplet loss with random negatives (slower convergence and noisier gradients without hard negative mining).
- **Cost:** In-batch negatives are sampled proportionally to item frequency, introducing popularity bias that must be corrected explicitly (see Decision 3).
- **Measured Result:** Stable convergence within 12 epochs on CPU (`< 30s` per run) with clean semantic separation in 2D PCA projections across 6 mock cuisines and real Instacart departments.

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm if you want to highlight the temperature scaling hyperparameter (`tau`) here.

---

### 3. LogQ Popularity Correction

- **ADR:** [ADR 001: Two-Tower + FAISS](adr/001-two-tower-faiss.md), [ADR 007: ML Rigor & Anti-Leakage](adr/007-ml-rigor-anti-leakage-and-dataset-limitations.md)
- **Problem:** Because In-Batch Softmax samples negatives proportional to empirical item frequency `Q(i)`, popular items get penalized too heavily as negatives or dominate logits unfairly depending on batch composition, collapsing catalog coverage and hurting tail recall.
- **Choice:** Subtract `log(Q(i))` from training logits (Google's LogQ sampling bias correction) and expose an offline A/B endpoint (`GET /inspect/logq-ab`) so learners can observe the effect directly.
- **Rejected Alternatives:** Uniform random negative sampling (requires extra item-tower forward passes per step); post-hoc popularity dampening only (does not fix the learned embedding geometry).
- **Cost:** Requires tracking empirical item frequencies over the training split and smoothing zero-frequency items.
- **Measured Result:** On the 1k-item Instacart benchmark (post-ADR 007), enabling LogQ improves Recall@10 by **`+12.75 pp`** and increases catalog coverage without extra serving latency.

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm whether to include a brief note on why LogQ is one of the highest-leverage levers learners see in the A/B lab.

---

### 4. FAISS `IndexFlatIP` and When It Stops Being Enough

- **ADR:** [ADR 001: Two-Tower + FAISS](adr/001-two-tower-faiss.md)
- **Problem:** Serving needs fast inner-product search over L2-normalized item vectors with a clean `VectorIndex` port so the index implementation can evolve without changing application code.
- **Choice:** `FaissVectorIndex` backed by exact `faiss.IndexFlatIP` behind the `domain.ports.VectorIndex` protocol.
- **Rejected Alternatives:** `IndexIVFPQ` or `IndexHNSWFlat` from day one (adds training/recall-tuning complexity with zero accuracy benefit at `< 10k` items); pure NumPy brute force (misses the opportunity to teach the FAISS API and serialization).
- **Cost:** Exact search scales linearly `O(N * D)` with catalog size `N`.
- **When It Stops Being Enough:** Above roughly `50k` to `100k` active items under strict `< 10 ms` p99 budgets, exact `IndexFlatIP` becomes CPU-bound and should be swapped behind `VectorIndex` for `IndexHNSWFlat` or `IndexIVFPQ` with recall-vs-latency tuning.
- **Measured Result:** Sub-millisecond retrieval on both `300`-item and `1,000`-item catalogs (total end-to-end serving latency around `23 ms` including Redis, PyTorch User Tower, PostgreSQL enrichment, and Stage-2 ranking).

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm the `50k-100k` crossover threshold and whether you want to note single-node memory footprint.

---

### 5. A Second Ranking Stage with Cross Features

- **ADR:** [ADR 003: Two-Stage Ranking & Popularity Baseline](adr/003-two-stage-ranking-and-popularity-baseline.md)
- **Problem:** Two-Tower retrieval cannot evaluate direct user-item interaction features (price alignment, cuisine match, delivery speed, merchant rating, personal reorder affinity) because user and item towers never meet until the final dot product.
- **Choice:** A lightweight PyTorch `CrossFeatureRanker` MLP implementing `domain.ports.CandidateRanker`, trained out-of-fold on Stage-1 candidates with 6 explicit cross features, plus per-feature attribution (`explain_candidate`) for the Funnel X-Ray.
- **Rejected Alternatives:** Heavy GBDT/LightGBM pipeline as first ranker (adds a second ML runtime); no Stage 2 (leaves business and user-item cross signals unused).
- **Cost:** Adds a few milliseconds of online inference over the top-K candidates and requires strict out-of-fold training (ADR 007) to prevent Stage-2 overfitting on Stage-1 in-sample scores.
- **Measured Result:** On the leak-free 300-item Instacart slice (3 seeds), Stage-2 OOF lifts Recall@10 from `45.08% ± 0.97%` (Stage 1) to `53.93% ± 1.89%` (and `55.27% ± 2.44%` with Multi-Source candidates).

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm whether to mention why a small interpretable MLP was preferred over a deeper model for attribution clarity in the Funnel X-Ray.

---

### 6. Multi-Source Candidate Generation (Two-Tower + Personal History)

- **ADR:** [ADR 007: ML Rigor & Anti-Leakage](adr/007-ml-rigor-anti-leakage-and-dataset-limitations.md)
- **Problem:** After removing data leakage in Stage 12, pure Two-Tower retrieval lagged behind a simple **Personal History** repeat-order baseline (`45.08%` vs `55.85%` on the 300-item slice), because dense embeddings smooth over exact item memorization.
- **Choice:** Merge candidates from two independent retrieval sources before Stage-2 ranking: (1) FAISS Two-Tower semantic retrieval and (2) the user's recent Personal History from `OrderRepository`, mirroring how production delivery apps combine discovery and reorder generators.
- **Rejected Alternatives:** Overfitting user ID embeddings to memorize history (destroys cold-start and discovery); heuristic blending rules outside Stage 2 (harder to tune than letting Stage-2 rank the unified pool).
- **Cost:** One additional indexed read (`order_repo.list_by_user`) on the online path and deduplication before Stage-2 scoring.
- **Measured Result:** On the 1k-item Instacart benchmark (`788 users x 996 items x 60k`, 3 seeds), Multi-Source Stage-2 reaches **`44.61% ± 0.16%`** Recall@10, beating Personal History (`44.40%`), Popularity (`15.02%`), and Random (`1.00%`), while preserving **`9.98% ± 0.19%`** Filtered Discovery Recall@10 (**10x Random**).

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm framing around why real systems separate recall generators (discovery vs. repeat) and let Stage 2 arbitrate.

---

### 7. Evaluation Protocol: Chronological 3-Way Split, Leak-Free Profiles, Baselines, Multiple Seeds

- **ADR:** [ADR 007: ML Rigor & Anti-Leakage](adr/007-ml-rigor-anti-leakage-and-dataset-limitations.md)
- **Problem:** Early milestones (Stages 2 through 11) computed user aggregates across the entire dataset and trained Stage 2 on in-sample Stage-1 scores, inflating offline Recall@10 (e.g., `56.17%` in Stage 6).
- **Choice:** Chronological 3-way split (`60%` train / `20%` validation for out-of-fold Stage-2 training / `20%` held-out test), `build_leak_free_profiles` (train split only), train-only user vocabulary with `UNK_IDX` and `user_id_dropout=0.15`, four mandatory baselines (Random, Popularity, Personal History, Filtered Discovery + Zero-History Cold-Start), and multi-seed mean ± std reporting.
- **Rejected Alternatives:** Random interaction split (leaks future orders into past predictions); single-seed reporting (hides variance on small slices).
- **Cost:** Lower headline numbers than leaky evaluation and ~3x longer offline benchmark runs across seeds.
- **Measured Result:** Honest, reproducible benchmarks with tight standard deviations (`± 0.16%` on 1k-item Stage-2) and explicit separation between pre-ADR 007 and post-ADR 007 milestones.

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm whether to call out the exact lesson this teaches learners about offline metric traps.

---

### 8. Online Serving: Cache-Aside Feature Store, Business Post-Filter, MMR Diversity

- **ADR:** [ADR 002: Storage & Feature Store](adr/002-storage-and-feature-store.md), [ADR 003: Two-Stage Ranking](adr/003-two-stage-ranking-and-popularity-baseline.md)
- **Problem:** Online recommendations must read user features with sub-millisecond latency, survive Redis outages without HTTP 500, enforce hard business rules (open hours including overnight spans), and prevent single-cuisine filter bubbles.
- **Choice:** Cache-aside `RedisFeatureStore` with graceful fallback to PostgreSQL (`get_user_features` / `get_many_user_features` return empty on `RedisError`), FAISS over-fetching followed by `Restaurant.is_open_at(hour)` post-filtering, and pure-function Maximal Marginal Relevance (`apply_mmr_reranking` with `diversity_lambda` and `max_per_category`).
- **Rejected Alternatives:** Hard-failing requests when Redis is unreachable; encoding open/closed hours solely as soft model features (can still recommend closed restaurants).
- **Cost:** Over-fetching from FAISS (`top_k * 3`+) and maintaining a cache-invalidation/eviction path (`DELETE /cache/users/{user_id}`).
- **Measured Result:** Verified live under simulated Redis outages (automatic fallback to PostgreSQL and startup samples with zero HTTP 500s) and live cache HIT vs. MISS latency inspection.

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm if you want to highlight `SampleUserService` batching (`MGET` + SQL `IN`) here as part of serving hygiene.

---

### 9. Write Path: Idempotency Keys, Row Locks, Redis Streams, DLQ

- **ADR:** [ADR 004: Order Feedback & Alembic](adr/004-online-order-feedback-and-alembic.md), [ADR 005: Production Ingestion & Reliability](adr/005-production-ingestion-and-reliability.md), [ADR 006: Async Ingestion via Redis Streams](adr/006-async-ingestion-redis-streams.md)
- **Problem:** Network retries can duplicate orders and corrupt user aggregates (`avg_ticket`, `order_count`); concurrent writes can race on read-modify-write updates; out-of-order Redis updates can overwrite newer user state with stale cache entries; burst traffic needs decoupled ingestion.
- **Choice:** Mandatory `Idempotency-Key` header (`400` if missing, `200` with `Idempotent-Replay: true` on replay), PostgreSQL transaction with `SELECT ... FOR UPDATE` row locks and `O(1)` incremental user aggregates (`Alembic 0002`), atomic Redis Lua script enforcing monotonic `version` checks, and an async ingestion path (`POST /ingest/orders/async`) backed by Redis Streams consumer groups and a Dead Letter Queue (`orders:dlq`).
- **Rejected Alternatives:** Best-effort deduplication in memory (lost on restart); recomputing user averages with `AVG()` over full order history on every write (`O(N)` per order); Kafka for a single-machine educational stack (heavy operational footprint compared to Redis Streams already in the stack).
- **Cost:** Slightly higher write-path lock contention per user row and maintaining a separate worker process (`python -m food_recsys.worker`) for async mode.
- **Measured Result:** Verified under 10-thread concurrent order ingestion tests, idempotent replay checks, version monotonicity tests, and live DLQ routing for unrecoverable payloads.

> [!NOTE]
> **Maintainer rationale (draft for review):** Confirm whether to add a short note on why Redis Streams was chosen over Kafka for this learning track.

---

## Limitations

1. **Dataset scale:** The benchmarks run on bounded slices (`300` items / `20k` interactions and `1,000` items / `60k` interactions) so learners can train, inspect, and reproduce results on a laptop CPU. Latency and retrieval tradeoffs change significantly at `100k+` items and millions of users.
2. **Instacart grocery-to-restaurant mapping:** Instacart models grocery basket reorders rather than restaurant delivery. Operational attributes (`open_hour`, `close_hour`, `rating`, `avg_delivery_min`) are synthetic, and there is no spatial delivery radius. See [docs/dataset-mapping.md](dataset-mapping.md).
3. **Narrow margin over Personal History on the 1k-item benchmark:** On the 1k-item Instacart benchmark (`788 users x 996 items x 60k`, 3 seeds), Multi-Source Stage-2 reaches `44.61% ± 0.16%` Recall@10, only `+0.21 pp` above the Personal History baseline (`44.40%`). This reflects the high repeat-purchase nature of grocery staples: the primary value of Two-Tower + Stage-2 on this dataset shows up in **Filtered Discovery** (`9.98% ± 0.19%`, 10x Random) and **Zero-History Cold-Start** (`15.12% ± 2.89%`), where Personal History scores `0%`.
