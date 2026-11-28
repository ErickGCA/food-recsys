---
description: Canonical schemas for Users, Restaurants (Items), and Interactions across mock and real datasets.
---

# Data Contracts

All dataset adapters (Mock generator today, Instacart/Yelp tomorrow) MUST emit data conforming to these canonical schemas.

## 1. `User`
| Field | Type | Description |
| :--- | :--- | :--- |
| `user_id` | `str` | Stable unique user identifier |
| `avg_ticket` | `float` | Historical average order value (>= 0) |
| `preferred_cuisine` | `str` | Primary cuisine affinity (or `"unknown"` for cold-start) |

## 2. `Restaurant` (Item)
| Field | Type | Description |
| :--- | :--- | :--- |
| `restaurant_id` | `str` | Stable unique restaurant identifier |
| `name` | `str` | Human-readable restaurant name |
| `cuisine` | `str` | Primary cuisine category (e.g., `"pizza"`, `"japanese"`, `"burger"`, `"healthy"`, `"bakery"`, `"brazilian"`) |
| `price_tier` | `int` | Price tier from `1` (budget) to `4` (premium) |
| `rating` | `float` | Average rating from `1.0` to `5.0` |
| `avg_delivery_min` | `int` | Estimated delivery time in minutes (> 0) |

## 3. `Interaction` (Order Event)
| Field | Type | Description |
| :--- | :--- | :--- |
| `user_id` | `str` | Foreign key to `User.user_id` |
| `restaurant_id` | `str` | Foreign key to `Restaurant.restaurant_id` |
| `timestamp` | `datetime` | UTC timestamp of the order (used for temporal split) |
| `hour_of_day` | `int` | `0..23` — captures meal context (breakfast, lunch, dinner, late-night) |
| `day_of_week` | `int` | `0..6` (Monday=0 .. Sunday=6) — captures weekday vs. weekend habits |
| `order_value` | `float` | Monetary value of the order (> 0) |

## Storage Convention
- **Offline Training / Batch**: Parquet files under `data/raw/` and `data/processed/`.
- **Online Serving Metadata**: PostgreSQL (via `RestaurantRepository` / `UserRepository` Ports).
- **Online Feature Store & Cache**: Redis (via `FeatureStore` Port — caches real-time user features and optional Top-K responses).
- **Online Vector Index**: FAISS index file under `artifacts/`.
