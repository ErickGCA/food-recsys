# System Architecture — Food RecSys

## 1. High-Level Flow (Offline vs. Online)

Food delivery recommendation separates heavy model training from low-latency serving:

```mermaid
flowchart LR
    subgraph Offline["Offline Pipeline (Batch)"]
        D["DatasetSource\n(Mock / Instacart)"] --> P["Feature Encoder\n(Temporal Split)"]
        P --> T["Two-Tower Trainer\n(PyTorch)"]
        T --> IT["Item Tower\n(Catalog Encoding)"]
        IT --> F[("FAISS Index\n(Cosine / IP)")]
        D --> PG[("PostgreSQL 16\n(Catalog & Users)")]
        D --> RD[("Redis 7\n(Online Feature Store)")]
    end

    subgraph Online["Online Serving (FastAPI)"]
        REQ["POST /recommend\n(user_id, hour, day)"] --> RD
        RD -->|"User Features"| UT["User Tower\n(1 forward pass)"]
        UT --> F
        F -->|"Top-50 Candidates"| PG
        PG -->|"Open-Hour Filter"| RK["Stage-2 Ranker\n(Cross-Feature MLP)"]
        RK -->|"Top-K + Timings"| RES["Ranked Response"]
    end
```

## 2. Clean / Hexagonal Layers

- **`domain/`**: Pure business entities (`User`, `Restaurant`, `Interaction`, `Recommendation`) and Ports (`DatasetSource`, `RestaurantRepository`, `UserRepository`, `FeatureStore`, `VectorIndex`). Zero framework imports.
- **`application/`**: Use cases (`TrainPipeline`, `RecommendService`) that depend strictly on `domain` Ports.
- **`infrastructure/`**: Concrete Adapters:
  - `data/`: `MockFoodDataset` (v1) and future `InstacartDataset` / `YelpDataset` (v2).
  - `ml/`: `TwoTowerModel` (PyTorch), `FeaturePreprocessor`, `Trainer`, and offline evaluator (`Recall@K`, `NDCG@K`).
  - `vector_db/`: `FaissVectorIndex` (`IndexFlatIP` on L2-normalized vectors).
  - `storage/`: `PostgresRestaurantRepository`, `PostgresUserRepository`, and `RedisFeatureStore`.
- **`api/`**: FastAPI application, request/response schemas, healthcheck, and dependency injection wiring.

## 3. Why This Scales (iFood-Style Delivery Context)

1. **Sub-millisecond Candidate Generation**: Item embeddings are precomputed offline; serving runs only a single User Tower forward pass + FAISS lookup.
2. **Low-Latency Online Feature Store (Redis)**: User features are read in sub-millisecond time instead of hitting analytical tables on every request.
3. **Temporal Meal Context**: `hour_of_day` and `day_of_week` are inputs to the User Tower, allowing the same user to receive bakery/coffee recommendations at 08:00 and pizza/burger recommendations on Friday at 21:00.
4. **Adapter Swappability**: Storage, vector DB, and dataset sources sit behind `Protocol` Ports, keeping unit tests container-free and infrastructure swappable.
