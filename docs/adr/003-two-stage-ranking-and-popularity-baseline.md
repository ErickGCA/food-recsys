# ADR-003: Two-Stage Retrieval + Ranking and Popularity Baseline

- **Status**: Accepted
- **Date**: 2026-11-28

## Context
Stage-1 Two-Tower + FAISS retrieval scales to millions of items in milliseconds, but its late interaction (cosine similarity only) cannot directly compute fine-grained `(user, item)` cross-features such as exact historical reorder count of a specific item by a specific user or exact ticket gap. Furthermore, evaluating only against a random baseline is too weak for production RecSys; real benchmarks must also compare against a **Popularity Baseline** (always recommending the globally most-ordered items).

## Decision
1. **Add Stage-2 Ranking (`CandidateRanker` Port)**:
   - Stage 1 (Two-Tower + FAISS) over-fetches Top-N candidates (e.g., 50) and applies business post-filtering (`is_open_at`).
   - Stage 2 (`CrossFeatureRanker`, a lightweight PyTorch MLP) re-scores those candidates using `(user, item)` cross-features (`retrieval_score`, `cuisine_match`, `price_gap`, `rating_norm`, `user_item_order_count`, `item_popularity`) trained with `BCEWithLogitsLoss` strictly on the training split.
2. **Add Popularity Baseline**:
   - `TwoTowerTrainer` reports `Recall@K` and `NDCG@K` for **Random**, **Popularity**, **Stage-1 Two-Tower**, and **Stage-1 + Stage-2 Ranked**.
3. **Expose Stage-by-Stage Latency Timings**:
   - `RecommendService` records millisecond timings for `user_lookup`, `user_tower`, `faiss_search`, `enrichment`, and `ranking` to enable p50/p95/p99 observability.

## Consequences
- **Positive**: Mirrors the industry-standard multi-stage funnel (Retrieval -> Filtering -> Ranking) used at iFood/DoorDash/Uber Eats; boosts `NDCG@K` without hurting retrieval latency; keeps `domain/` and `application/` decoupled via `CandidateRanker` `Protocol`.
- **Trade-off**: Adds a small serialized artifact (`ranker.pt`) and an extra training step (~2s on CPU).
