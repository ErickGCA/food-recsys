# ADR 007: ML Evaluation Rigor, Anti-Leakage Guarantees, and Dataset Limitations

- **Status**: Accepted
- **Date**: 2026-11-28

## Context

An honest audit of our initial two-stage offline evaluation surfaced five important ML methodology risks:

1. **Stage-2 Stacking Leakage**: Training `CrossFeatureRanker` on the same `train_interactions` already seen by Stage-1 `TwoTowerModel` inflated `retrieval_score` on positive examples relative to unseen validation data.
2. **Feature / Target Leakage in Aggregated Profiles**: Computing `Restaurant.rating` from full-dataset reorder rates and `User.preferred_cuisine` / `User.avg_ticket` over all interactions leaked future validation statistics into training features.
3. **User-ID Memorization vs. Generalization**: Including `nn.Embedding(num_users, 32)` helps repeat-order prediction, but without regularization or sliced evaluation it hides how well the model generalizes to *new items* (Discovery) and *brand-new users* (Cold-Start).
4. **Small Head-Only Catalog & Single Seed**: Evaluating only on 300 top-frequency items with a single seed (`42`) overstates absolute Recall@10 compared to larger, longer-tail catalogs.
5. **Domain Adaptation Limitations (Instacart -> Food Delivery)**: Instacart is a public grocery market-basket dataset; it lacks real restaurant operating hours, delivery times, and prices. Mapping products to `Restaurant` entities uses synthetic `price_tier` per department, `avg_delivery_min=30`, and `open_hour=0..23`, meaning the `is_open_at(hour)` post-filter is a no-op on Instacart (while actively tested on `MockFoodDataset`).

## Decision

1. **Chronological 3-Way Split (`60% / 20% / 20%`)**:
   - `temporal_three_way_split()` partitions interactions strictly by timestamp into `stage1_train` (60%), `stage2_train` (20%, out-of-fold for Stage-1), and `test_interactions` (20%, untouched holdout).
   - `CrossFeatureRanker.fit()` trains on `stage2_train` using `history_interactions=stage1_train` for historical `(user, item)` and item popularity counters — eliminating stacking bias.
2. **Leak-Free Profile Aggregation (`build_leak_free_profiles`)**:
   - `User.preferred_cuisine`, `User.avg_ticket`, and `Restaurant.rating` are recomputed strictly from `stage1_train`. Unseen entities fall back to neutral priors (`preferred_cuisine="unknown"`, global mean ticket, `rating=4.0`).
   - `InstacartDatasetAdapter` no longer computes `reordered.mean()` over the full dataset.
3. **User-ID Dropout, Fair Baselines & Sliced Evaluation**:
   - `FeatureEncoder.fit()` indexes only users observed in `stage1_train` so unseen users map cleanly to the trained `UNK_IDX (0)` vector rather than untrained random rows.
   - `TrainingConfig.user_id_dropout = 0.15` randomly masks `user_idx -> UNK_IDX (0)` during Stage-1 batches.
   - `TrainingResult` reports **Personal History Baseline** (each user's own most-ordered items, backfilled with popularity) alongside Random and Global Popularity.
   - **Filtered Discovery (`discovery_val_metrics`)**: evaluates unseen `(user, item)` test pairs after excluding already-ordered items from the candidate list before cutting Top-K (with zero silent fallback when empty).
   - **True Zero-History Cold-Start (`cold_start_val_metrics`)**: masks `user_id`, `preferred_cuisine="unknown"`, and `avg_ticket=global_mean` so only session context `(hour, day)` is used.
4. **Scalable Multi-Seed CLI**:
   - `food_recsys.cli` exposes `--max-users`, `--max-items`, `--max-interactions`, and `--seeds` (reporting `mean +/- std` across seeds).
5. **Transparent Documentation of Dataset Limitations**:
   - Keep `InstacartDatasetAdapter` clearly documented as a grocery-to-delivery proxy for real co-occurrence and repeat-purchase dynamics, while `MockFoodDataset` validates time-of-day operating hours (`is_open_at`). Future adapters (e.g., Yelp Open Dataset) can plug into `DatasetSource` without modifying ML or API code.

## Consequences

- Headline Recall@10 numbers on Instacart will naturally be lower (and more honest) once leakage is removed and catalog size increases — which is the expected outcome of rigorous offline evaluation.
- Multi-seed and sliced metrics (Overall vs. Discovery vs. Cold-Start) give clear visibility into memorization vs. generalization trade-offs.
