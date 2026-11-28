"""Background consumer-group worker draining order events from Redis Streams.

Run via:
    uv run python -m food_recsys.worker          # continuous consumer loop
    uv run python -m food_recsys.worker --once   # drain one batch and exit
"""

import argparse
import logging

from food_recsys.application.order_service import OrderService
from food_recsys.infrastructure.config import AppSettings
from food_recsys.infrastructure.observability import configure_structured_logging
from food_recsys.infrastructure.storage.postgres_models import (
    create_db_engine,
    init_schema,
)
from food_recsys.infrastructure.storage.postgres_repositories import PostgresOrderRepository
from food_recsys.infrastructure.storage.redis_feature_store import RedisFeatureStore
from food_recsys.infrastructure.storage.redis_streams import RedisStreamOrderBroker

logger = logging.getLogger("food_recsys.worker")


def run_worker(consumer_name: str = "worker-1", once: bool = False) -> None:
    """Connect to PostgreSQL + Redis Streams and consume order events idempotently."""
    configure_structured_logging()
    settings = AppSettings()
    engine = create_db_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
    )
    init_schema(engine)

    order_service = OrderService(
        order_repo=PostgresOrderRepository(engine),
        feature_store=RedisFeatureStore.from_url(
            settings.redis_url, ttl_seconds=settings.feature_ttl_seconds
        ),
    )
    broker = RedisStreamOrderBroker.from_url(settings.redis_url)
    broker.ensure_consumer_group()

    logger.info("worker_started")
    while True:
        stats = broker.consume_once(
            order_service=order_service,
            consumer_name=consumer_name,
            count=50,
            block_ms=100 if once else 2000,
        )
        if stats.processed or stats.replays or stats.dead_lettered:
            print(
                f"Worker batch | processed={stats.processed} "
                f"| replays={stats.replays} | dlq={stats.dead_lettered}"
            )
        if once:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consume async order events from Redis Streams.")
    parser.add_argument("--consumer", default="worker-1", help="Consumer name inside group.")
    parser.add_argument("--once", action="store_true", help="Process one batch and exit.")
    args = parser.parse_args()
    run_worker(consumer_name=str(args.consumer), once=bool(args.once))
