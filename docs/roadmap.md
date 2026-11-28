# Product & Learning Platform Roadmap

This roadmap outlines the evolution of `food-recsys` from a production-inspired Two-Stage RecSys backend into an **Interactive RecSys Learning Lab** — allowing engineers and learners to inspect how neural retrieval, vector search, ranking, and caching behave in real time.

---

## Phase 1 — Funnel X-Ray (Inspecting a Live Request) *(Implemented)*

**Goal**: Make every stage of `POST /recommend` transparent and explainable.

- **Stage-1 vs. Stage-2 Diff**: Show side-by-side rankings from FAISS cosine retrieval (Stage 1) and the Cross-Feature MLP Ranker (Stage 2), including rank deltas (`+4`, `-2`).
- **Per-Item Feature Attribution ("Why #1?")**: Expose the exact 6 cross-feature values (`retrieval_score`, `cuisine_match`, `price_gap`, `rating_norm`, `user_item_reorders`, `item_popularity`) for any recommended item.
- **Post-Filter Transparency**: Report how many Stage-1 candidates were filtered out by business rules (e.g., `is_open_at`).
- **Planned Backend Contract**:
  - `POST /inspect/funnel` returning `stage1_candidates`, `filtered_out_count`, `stage2_ranked`, and per-item feature breakdowns.

---

## Phase 2 — Training Time Machine (Visualizing Representation Learning) *(Implemented)*

**Goal**: Show how random weights self-organize into semantic embedding clusters via backpropagation.

- **Epoch Snapshots**: Persist 2D PCA projections and offline metrics (`loss`, `Recall@10`, `NDCG@10`) at checkpoints (e.g., epochs `0, 1, 3, 6, 12`) into `artifacts/training_snapshots.json`.
- **Interactive Epoch Scrubber**: Dragging from epoch `0` (random cloud) to epoch `12` animates the clusters forming in real time alongside the loss/Recall curves.
- **Planned Backend Contract**:
  - `GET /inspect/epochs` serving the persisted epoch snapshots and metric curves.

---

## Phase 3 — Product Trade-off Playground (Real-World Delivery Levers) *(Implemented)*

**Goal**: Let users experiment interactively with real-world RecSys trade-offs without retraining.

- **Diversity Slider (MMR — Maximal Marginal Relevance)** *(Implemented)*: Parameter `diversity_lambda` (`0.0` pure relevance -> `1.0` exploration) + optional `max_per_category` cap to counter filter bubbles and surface long-tail categories.
- **LogQ A/B Comparison** *(Implemented)*: Compare models trained with and without LogQ popularity correction (`GET /inspect/logq-ab`) to visualize *Popularity Bias* live.
- **Redis Cache Hit vs. Miss Lab** *(Implemented)*: Endpoint/button to evict a single user's Redis key (`DELETE /cache/users/{user_id}`) so users can observe latency jump on cache miss (PostgreSQL) and drop back to `< 1 ms` on cache hit (Redis).
- **Cold-Start Journey** *(Implemented)*: Start from a brand-new user and watch the live `YOU` vector migrate across the embedding space after placing orders via `POST /orders`.

---

## Phase 4 — Dedicated Frontend Repository (Guided Learning Tracks)

**Goal**: Separate presentation from backend/ML engineering once inspection APIs stabilize.

- Build a dedicated React / Next.js + Tailwind frontend repository consuming this FastAPI service.
- Structure guided interactive lessons:
  1. *What is an Embedding?* (Epoch Time Machine)
  2. *Why Two-Tower + FAISS Scales* (Latency & Vector Search)
  3. *Popularity Bias & LogQ Correction* (A/B Comparison)
  4. *Retrieval vs. Ranking & Diversity* (Funnel X-Ray & MMR)
