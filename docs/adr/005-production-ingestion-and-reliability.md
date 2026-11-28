# ADR-005: Production Ingestion Hardening & Backend Reliability

- **Status**: Accepted
- **Date**: 2026-11-28

## Context
Real-time order ingestion introduces failure modes absent in offline batch pipelines: duplicate retries, Read-Modify-Write race conditions on concurrent orders for the same user, stale out-of-order Redis cache overwrites, cascading failures when Redis is temporarily unreachable, missing observability correlation, and unprotected write endpoints.

## Decision
1. **Strict Idempotency**: `POST /orders` requires an `Idempotency-Key` header (returns `400 Bad Request` if missing). Enforced via a PostgreSQL `UNIQUE` constraint on `orders.idempotency_key`; duplicate keys return `200 OK` with `Idempotent-Replay: true` without mutating state.
2. **Atomic ACID Ingestion + Row-Level Locking**: Execute idempotency lookup, `SELECT ... FOR UPDATE` on `users`, `INSERT` into `orders`, and O(1) incremental aggregate updates (`order_count += 1`, `total_spend += order_value`, `version += 1`) inside a single database transaction.
3. **Monotonic Versioned Redis Writes + Graceful Degradation**: Update `user:features:{user_id}` via an atomic Lua script that only overwrites if `new_version >= cached_version`. Catch `RedisError` on read/write paths so Redis outages degrade gracefully to PostgreSQL instead of HTTP 500.
4. **Observability**: Structured JSON logging with `X-Request-ID` propagation via `contextvars` and Prometheus metrics exposed at `GET /metrics`.
5. **Security**: Constant-time `X-API-Key` authentication on mutating endpoints (`POST /orders`, `POST /ingest/orders`), sliding/fixed-window rate limiting (`429 Too Many Requests` + `Retry-After`), and sanitized global error responses carrying `request_id`.

## Consequences
- **Positive**: Eliminates duplicate writes and lost updates under concurrency; provides sub-millisecond cache safety and production-grade observability.
- **Next Evolution**: Asynchronous event streaming (Redis Streams / Kafka) can be layered cleanly on top of the idempotent ingestion contract.
