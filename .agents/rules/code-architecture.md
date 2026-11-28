---
description: Clean / Hexagonal Architecture boundaries, dependency injection, and Python typing standards.
---

# Code Architecture Rules

## Layer Structure (`src/food_recsys/`)

```text
src/food_recsys/
├── domain/          # Pure entities, value objects, and Ports (typing.Protocol)
├── application/     # Use cases and orchestration services
├── infrastructure/  # Concrete Adapters (PyTorch, FAISS, SQLite/Parquet, Mock/Real datasets)
└── api/             # FastAPI routers, HTTP DTOs, and dependency wiring
```

## Dependency Direction (Non-Negotiable)

- **`domain/`**: MUST NOT import `fastapi`, `torch`, `faiss`, `sqlalchemy`, `psycopg`, `redis`, `pandas`, or any `infrastructure/` or `api/` module. Only Python stdlib and `pydantic` are allowed.
- **`application/`**: May import `domain/` only. Receives adapters through constructor injection typed as `domain` `Protocol`s.
- **`infrastructure/`**: Implements `domain` `Protocol`s (e.g., `DatasetSource`, `RestaurantRepository`, `VectorIndex`, `EmbeddingEncoder`).
- **`api/`**: Thin HTTP boundary. Translates HTTP requests into `application/` calls via FastAPI `Depends`. No business logic or ML math inside route handlers.

## Style & Design Standards

- **Interfaces**: Prefer `typing.Protocol` over abstract base classes (`ABC`) for Ports.
- **Immutability**: Prefer frozen Pydantic models (`ConfigDict(frozen=True)`) or frozen dataclasses for domain entities and configs.
- **No Magic Numbers**: All hyperparameters, feature dimensions, and paths live in typed config objects (`pydantic-settings` or frozen config classes).
- **Explicit Typing**: Full type annotations on all functions and methods (`mypy --strict` must pass).
