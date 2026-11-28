# ADR-006: Asynchronous Order Ingestion with Redis Streams & Dead-Letter Queue

- **Status**: Accepted
- **Date**: 2026-11-28

## Context
Synchronous order ingestion (`POST /orders`) guarantees immediate consistency, but under traffic spikes (e.g., Friday 20:00 dinner peak), decoupling HTTP acceptance from database writes protects API latency and absorbs bursts cleanly.

## Decision
Add an asynchronous ingestion path backed by **Redis Streams** (zero extra infrastructure beyond our existing Redis 7 container):
1. **Producer (`POST /ingest/orders/async`)**: validates payload, requires `X-API-Key` and `Idempotency-Key`, publishes the event to stream `orders:stream` via `XADD`, and immediately returns `202 Accepted` with the stream `event_id`.
2. **Consumer Group Worker (`uv run python -m food_recsys.worker`)**: reads via `XREADGROUP` (group `order-ingestors`), delegates to the exact same idempotent `OrderService.record_order(...)`, and acknowledges via `XACK`.
3. **Dead-Letter Queue (`orders:dlq`)**: poison/unrecoverable events (e.g., unknown `restaurant_id` or malformed fields) are routed to `orders:dlq` with the error reason and acknowledged so they never block the consumer group.

## Consequences
- **Positive**: Demonstrates full event-driven architecture (Producer -> Stream -> Consumer Group -> Idempotent Consumer -> DLQ) with at-least-once delivery semantics made safe by our PostgreSQL `UNIQUE(idempotency_key)` constraint.
- **Trade-off**: Eventual consistency on the async path (features update as soon as the worker processes the event, typically < 10 ms).
