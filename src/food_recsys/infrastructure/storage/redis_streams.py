"""Redis Streams producer, consumer group processor, and Dead-Letter Queue (DLQ)."""

import logging
from dataclasses import dataclass
from typing import Protocol

from redis import Redis
from redis.exceptions import ResponseError

from food_recsys.application.order_service import OrderService, RestaurantNotFoundError

logger = logging.getLogger("food_recsys.streams")

DEFAULT_STREAM_KEY = "orders:stream"
DEFAULT_DLQ_KEY = "orders:dlq"
DEFAULT_GROUP_NAME = "order-ingestors"


class _StreamRedisProtocol(Protocol):
    """Minimal Redis Streams subset used by RedisStreamOrderBroker."""

    def xadd(self, name: str, fields: dict[str, str]) -> str | bytes: ...

    def xgroup_create(
        self,
        name: str,
        groupname: str,
        id: str = "$",
        mkstream: bool = False,
    ) -> object: ...

    def xreadgroup(
        self,
        groupname: str,
        consumername: str,
        streams: dict[str, str],
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]: ...

    def xack(self, name: str, groupname: str, *ids: str) -> int: ...


@dataclass(frozen=True)
class WorkerBatchStats:
    """Counts produced by one consumer polling cycle."""

    processed: int = 0
    replays: int = 0
    dead_lettered: int = 0


class RedisStreamOrderBroker:
    """Publishes and consumes order ingestion events via Redis Streams + DLQ."""

    def __init__(
        self,
        client: _StreamRedisProtocol,
        stream_key: str = DEFAULT_STREAM_KEY,
        dlq_key: str = DEFAULT_DLQ_KEY,
        group_name: str = DEFAULT_GROUP_NAME,
    ) -> None:
        self._client = client
        self._stream_key = stream_key
        self._dlq_key = dlq_key
        self._group_name = group_name

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        stream_key: str = DEFAULT_STREAM_KEY,
        dlq_key: str = DEFAULT_DLQ_KEY,
        group_name: str = DEFAULT_GROUP_NAME,
    ) -> "RedisStreamOrderBroker":
        client: Redis = Redis.from_url(redis_url, decode_responses=True)
        return cls(
            client=client,  # type: ignore[arg-type]
            stream_key=stream_key,
            dlq_key=dlq_key,
            group_name=group_name,
        )

    def ensure_consumer_group(self) -> None:
        """Idempotently create the Redis consumer group (and stream if missing)."""
        try:
            self._client.xgroup_create(
                name=self._stream_key,
                groupname=self._group_name,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def publish_order_event(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
        idempotency_key: str,
    ) -> str:
        """Append an order event to the Redis Stream and return its stream event ID."""
        raw_id = self._client.xadd(
            self._stream_key,
            {
                "user_id": user_id,
                "restaurant_id": restaurant_id,
                "order_value": str(order_value),
                "idempotency_key": idempotency_key,
            },
        )
        return raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)

    def consume_once(
        self,
        order_service: OrderService,
        consumer_name: str = "worker-1",
        count: int = 50,
        block_ms: int = 1000,
    ) -> WorkerBatchStats:
        """Read up to `count` pending/new events, ingest idempotently, and ACK or DLQ."""
        self.ensure_consumer_group()
        batches = self._client.xreadgroup(
            groupname=self._group_name,
            consumername=consumer_name,
            streams={self._stream_key: ">"},
            count=count,
            block=block_ms,
        )
        processed = 0
        replays = 0
        dead_lettered = 0

        for _stream, entries in batches:
            for event_id, fields in entries:
                try:
                    user_id = fields["user_id"]
                    restaurant_id = fields["restaurant_id"]
                    order_value = float(fields["order_value"])
                    idem_key = fields["idempotency_key"]

                    result = order_service.record_order(
                        user_id=user_id,
                        restaurant_id=restaurant_id,
                        order_value=order_value,
                        idempotency_key=idem_key,
                    )
                    if result.is_replay:
                        replays += 1
                    else:
                        processed += 1
                except (KeyError, ValueError, RestaurantNotFoundError) as exc:
                    dead_lettered += 1
                    dlq_fields = dict(fields)
                    dlq_fields["original_event_id"] = event_id
                    dlq_fields["error"] = str(exc)
                    self._client.xadd(self._dlq_key, dlq_fields)
                    logger.warning(
                        "order_event_dead_lettered",
                        extra={"error": str(exc)},
                    )
                finally:
                    self._client.xack(self._stream_key, self._group_name, event_id)

        return WorkerBatchStats(
            processed=processed,
            replays=replays,
            dead_lettered=dead_lettered,
        )
