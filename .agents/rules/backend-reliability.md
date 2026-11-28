---
description: Production backend reliability rules covering idempotency, concurrency, observability, resilience, and security.
---

# Backend Reliability & Ingestion Rules

## 1. Idempotency
- Every mutating ingestion endpoint (e.g., `POST /orders`) MUST require an `Idempotency-Key` header (return HTTP `400` if omitted) and enforce uniqueness at the database layer (`UNIQUE` constraint).
- Replaying an already-processed key MUST return HTTP `200` with `Idempotent-Replay: true` and MUST NOT double-increment aggregates.

## 2. Concurrency & Race Conditions
- Never perform multi-transaction Read-Modify-Write cycles on shared user aggregates.
- Use a single ACID transaction with row-level locking (`SELECT ... FOR UPDATE` on PostgreSQL) and O(1) incremental counters (`order_count`, `total_spend`, `version`).
- Cache writes to Redis MUST be monotonic by `version` (atomic Lua check) so out-of-order workers cannot overwrite newer state.

## 3. Resilience & Graceful Degradation
- Redis is a performance tier, never a single point of failure. Catch `redis.RedisError` on reads/writes, log a structured warning, increment fallback metrics, and fall back cleanly to PostgreSQL.

## 4. Observability
- Emit structured JSON logs carrying `request_id` (`X-Request-ID` header, auto-generated if absent).
- Instrument HTTP requests, stage latencies, cache hit/miss/error events, and order ingestion outcomes via Prometheus metrics (`/metrics`).

## 5. Security
- Protect mutating ingestion endpoints with constant-time `X-API-Key` verification (`hmac.compare_digest`).
- Enforce rate limiting returning `429 Too Many Requests` with `Retry-After`.
- Never expose raw SQL errors or Python stack traces in HTTP responses; return `{error_code, message, request_id}`.
