# ADR-004: Online Order Feedback Loop (`POST /orders`) and Alembic Migrations

- **Status**: Accepted
- **Date**: 2026-11-28

## Context
Previously, the API was read-only (`POST /recommend`), and relational tables were created via SQLAlchemy `Base.metadata.create_all()`. In production backend systems (similar to Flyway/Liquibase in Java/Spring), schema changes must be versioned and repeatable, and user actions (placing an order) must flow back into both the operational database (PostgreSQL) and the online Feature Store (Redis) without waiting for the next offline batch job.

## Decision
1. **Versioned Schema Migrations with Alembic**:
   - Add `alembic.ini` and `migrations/` wired to `AppSettings.database_url` and `Base.metadata`.
   - Maintain an explicit `orders` table with foreign keys to `users` and `restaurants` and a composite index on `(user_id, created_at)`.
2. **Online Feedback Loop (`POST /orders` -> `OrderService`)**:
   - Persist every new order in PostgreSQL via `OrderRepository`.
   - Incrementally update the user's `avg_ticket` and `preferred_cuisine` in PostgreSQL (`UserRepository`) AND immediately refresh `user:features:{user_id}` in Redis (`FeatureStore`).

## Consequences
- **Positive**: Closes the full read/write production loop; eliminates stale user features in Redis right after a purchase; keeps schema evolution reproducible via `uv run alembic upgrade head`.
- **Trade-off**: Synchronous feature recomputation adds a small write-path cost on `POST /orders` (in very high-throughput systems, this moves to Kafka/event streaming in v3).
