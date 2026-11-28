"""Integration tests for Redis Streams async ingestion, consumer group, and DLQ."""

from fastapi.testclient import TestClient

from food_recsys.api.app import create_app
from food_recsys.application.order_service import OrderService
from food_recsys.application.recommend_service import RecommendService
from food_recsys.domain.entities import Restaurant, User
from food_recsys.domain.ports import OrderEventPublisher
from food_recsys.infrastructure.storage.postgres_models import (
    create_db_engine,
    init_schema,
)
from food_recsys.infrastructure.storage.postgres_repositories import (
    PostgresOrderRepository,
    PostgresRestaurantRepository,
    PostgresUserRepository,
)
from food_recsys.infrastructure.storage.redis_feature_store import RedisFeatureStore
from food_recsys.infrastructure.storage.redis_streams import (
    DEFAULT_DLQ_KEY,
    DEFAULT_STREAM_KEY,
    RedisStreamOrderBroker,
)
from food_recsys.infrastructure.vector_db.faiss_index import FaissVectorIndex


class _InMemoryStreamRedis:
    """Minimal in-memory Redis Streams simulator for container-free tests."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.acked: set[str] = set()
        self._seq = 0
        self._kv: dict[str, str] = {}

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        del ex
        self._kv[name] = value
        return True

    def get(self, name: str) -> str | None:
        return self._kv.get(name)

    def xadd(self, name: str, fields: dict[str, str]) -> str:
        self._seq += 1
        event_id = f"1700000000000-{self._seq}"
        self.streams.setdefault(name, []).append((event_id, dict(fields)))
        return event_id

    def xgroup_create(
        self,
        name: str,
        groupname: str,
        id: str = "$",
        mkstream: bool = False,
    ) -> bool:
        del groupname, id
        if mkstream:
            self.streams.setdefault(name, [])
        return True

    def xreadgroup(
        self,
        groupname: str,
        consumername: str,
        streams: dict[str, str],
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        del groupname, consumername, block
        out: list[tuple[str, list[tuple[str, dict[str, str]]]]] = []
        for stream_key in streams:
            pending = [
                (eid, flds)
                for eid, flds in self.streams.get(stream_key, [])
                if eid not in self.acked
            ]
            if count is not None:
                pending = pending[:count]
            if pending:
                out.append((stream_key, pending))
        return out

    def xack(self, name: str, groupname: str, *ids: str) -> int:
        del name, groupname
        for eid in ids:
            self.acked.add(eid)
        return len(ids)


class _StubEncoder:
    def encode_user_vector(self, user: User, hour_of_day: int, day_of_week: int) -> list[float]:
        del user, hour_of_day, day_of_week
        return [1.0, 0.0]


class TestRedisStreamsAsyncIngestion:
    def test_async_publish_consume_idempotent_replay_and_dlq(self) -> None:
        engine = create_db_engine("sqlite:///:memory:")
        init_schema(engine)
        user_repo = PostgresUserRepository(engine)
        rest_repo = PostgresRestaurantRepository(engine)
        order_repo = PostgresOrderRepository(engine)

        rest_repo.upsert_many(
            [
                Restaurant(
                    restaurant_id="r_pizza",
                    name="Forneria",
                    cuisine="pizza",
                    price_tier=2,
                    rating=4.8,
                    avg_delivery_min=25,
                )
            ]
        )

        fake_redis = _InMemoryStreamRedis()
        feature_store = RedisFeatureStore(client=fake_redis)
        order_service = OrderService(order_repo=order_repo, feature_store=feature_store)
        broker = RedisStreamOrderBroker(client=fake_redis)
        assert isinstance(broker, OrderEventPublisher)

        index = FaissVectorIndex(dimension=2)
        index.add(["r_pizza"], [[1.0, 0.0]])
        rec_service = RecommendService(
            user_repo=user_repo,
            restaurant_repo=rest_repo,
            feature_store=feature_store,
            query_encoder=_StubEncoder(),
            vector_index=index,
        )
        client = TestClient(
            create_app(
                service_provider=lambda: rec_service,
                order_service_provider=lambda: order_service,
                event_publisher_provider=lambda: broker,
                api_key="dev-key",
            )
        )

        # 1. Publish valid order -> 202 Accepted
        r1 = client.post(
            "/ingest/orders/async",
            headers={"X-API-Key": "dev-key", "Idempotency-Key": "stream-idem-1"},
            json={"user_id": "u_async", "restaurant_id": "r_pizza", "order_value": 70.0},
        )
        assert r1.status_code == 202
        assert r1.json()["status"] == "accepted"

        # 2. Publish duplicate idempotency key -> queued safely
        r2 = client.post(
            "/ingest/orders/async",
            headers={"X-API-Key": "dev-key", "Idempotency-Key": "stream-idem-1"},
            json={"user_id": "u_async", "restaurant_id": "r_pizza", "order_value": 70.0},
        )
        assert r2.status_code == 202

        # 3. Publish poison event (unknown restaurant) -> queued then routed to DLQ
        r3 = client.post(
            "/ingest/orders/async",
            headers={"X-API-Key": "dev-key", "Idempotency-Key": "stream-bad-1"},
            json={"user_id": "u_async", "restaurant_id": "r_unknown", "order_value": 50.0},
        )
        assert r3.status_code == 202

        assert len(fake_redis.streams[DEFAULT_STREAM_KEY]) == 3

        # 4. Worker drains the stream: 1 created, 1 idempotent replay, 1 dead-lettered
        stats = broker.consume_once(order_service=order_service, count=10, block_ms=0)
        assert stats.processed == 1
        assert stats.replays == 1
        assert stats.dead_lettered == 1

        # Verify DB has exactly 1 order, Redis warmed, and DLQ captured the poison event
        assert len(order_repo.list_by_user("u_async")) == 1
        assert feature_store.get_user_features("u_async") is not None
        assert len(fake_redis.streams[DEFAULT_DLQ_KEY]) == 1
