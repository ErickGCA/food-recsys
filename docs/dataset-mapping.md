# Dataset Mapping Note: Instacart to Food Delivery

This document explains how `InstacartDatasetAdapter` ([`src/food_recsys/infrastructure/data/instacart_adapter.py`](../src/food_recsys/infrastructure/data/instacart_adapter.py)) maps the public **Instacart Market Basket** grocery dataset onto the `food-recsys` restaurant domain, and what that mapping limits.

## Why Instacart?

Large-scale public food-delivery interaction logs with timestamps, multi-order histories, and item categories are scarce. Instacart provides real multi-order user behavior with hour-of-day (`order_hour_of_day`), day-of-week (`order_dow`), sequential order numbers (`order_number`), and product categories (`departments.csv`), making it a practical proxy for testing temporal splits, popularity bias, and two-stage ranking without modifying any model, FAISS, or API code.

## Field Mapping

| Instacart Source | Canonical `food-recsys` Field | How It Is Derived |
| :--- | :--- | :--- |
| `orders.user_id` | `User.user_id` | Prefixed string (`u_<id>`), bounded to top `max_users` active users |
| `products.product_id` / `product_name` | `Restaurant.restaurant_id` / `name` | Each grocery product acts as a catalog item (`r_<id>`) |
| `departments.department` | `Restaurant.cuisine` | Grocery department (e.g., `produce`, `bakery`, `beverages`) acts as the item category |
| `departments.department` | `Restaurant.price_tier` | Deterministic lookup table (`1` for produce/bakery up to `4` for meat/alcohol) |
| `orders.order_hour_of_day` / `order_dow` | `Interaction.hour_of_day` / `day_of_week` | Real order timestamps preserved directly |
| `orders.order_number` + `days_since_prior_order` | `Interaction.timestamp` | Monotonic chronological sequence reconstructed per user |
| Derived per user (train split only) | `User.avg_ticket`, `User.preferred_cuisine` | Computed from training-window interactions via `build_leak_free_profiles` (ADR 007) |
| Deterministic hash of `product_id` | `Restaurant.rating`, `avg_delivery_min`, `open_hour`, `close_hour` | Synthetic operational metadata so business post-filters and Stage-2 cross features can run |

## What This Mapping Limits

1. **Strong grocery repeat-purchase bias:** Grocery shoppers reorder staples (bananas, milk, eggs) far more frequently than food-delivery diners repeat a single restaurant every week. That is why the **Personal History** baseline alone reaches `44.40%` Recall@10 on the 1k-item slice, making pure discovery harder to separate from repeat buying.
2. **Synthetic operational constraints:** `open_hour`, `close_hour`, `rating`, and `avg_delivery_min` are deterministic synthetic attributes, not real merchant telemetry. They exercise the post-filter and cross-feature code paths faithfully, but do not capture real delivery-time sensitivity.
3. **No geography or delivery radius:** Real food-delivery retrieval filters by user coordinates and merchant delivery polygon. Instacart has no spatial coordinates, so candidate retrieval operates over the full catalog slice (`300` or `1,000` items).
4. **Catalog scale:** Benchmarks run on bounded slices (`300` to `1,000` items, `20k` to `60k` interactions) so learners can train and iterate on a laptop CPU in under a minute. Production catalogs have tens of thousands of merchants and require approximate nearest neighbors (`IndexIVFPQ` / `HNSW`) instead of exact `IndexFlatIP`.

See [ADR 007](adr/007-ml-rigor-anti-leakage-and-dataset-limitations.md) and [docs/design.md](design.md) for the full evaluation protocol and benchmark numbers.
