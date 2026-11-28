"""Reliability tests: idempotency, concurrency, Redis resilience, security, observability."""

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from food_recsys.api.app import create_app
from food_recsys.application.order_service import OrderService
from food_recsys.application.recommend_service import RecommendService
from food_recsys.domain.entities import Restaurant, User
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
from food_recsys.infrastructure.vector_db.faiss_index import FaissVectorIndex


class _InMemoryRedis:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self._data[name] = value
        return True

    def get(self, name: str) -> str | None:
        return self._data.get(name)


class _FailingRedis:
    """Simulates a downed Redis instance to test graceful degradation."""

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        raise RedisConnectionError("Redis unavailable")

    def get(self, name: str) -> str | None:
        raise RedisConnectionError("Redis unavailable")


class _StubEncoder:
    def encode_user_vector(self, user: User, hour_of_day: int, day_of_week: int) -> list[float]:
        del user, hour_of_day, day_of_week
        return [1.0, 0.0]


def _make_harness(
    *,
    redis_client: _InMemoryRedis | _FailingRedis | None = None,
    api_key: str | None = "secret-key",
    rate_limit_per_minute: int = 120,
) -> tuple[TestClient, PostgresUserRepository, PostgresOrderRepository, RedisFeatureStore]:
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
                rating=4.7,
                avg_delivery_min=30,
                open_hour=0,
                close_hour=23,
            ),
            Restaurant(
                restaurant_id="r_sushi",
                name="Sushi Zen",
                cuisine="japanese",
                price_tier=3,
                rating=4.9,
                avg_delivery_min=35,
                open_hour=0,
                close_hour=23,
            ),
        ]
    )

    feature_store = RedisFeatureStore(client=redis_client or _InMemoryRedis())
    index = FaissVectorIndex(dimension=2)
    index.add(["r_pizza", "r_sushi"], [[1.0, 0.0], [0.0, 1.0]])

    rec_service = RecommendService(
        user_repo=user_repo,
        restaurant_repo=rest_repo,
        feature_store=feature_store,
        query_encoder=_StubEncoder(),
        vector_index=index,
    )
    order_service = OrderService(order_repo=order_repo, feature_store=feature_store)
    app = create_app(
        service_provider=lambda: rec_service,
        order_service_provider=lambda: order_service,
        api_key=api_key,
        rate_limit_per_minute=rate_limit_per_minute,
    )
    return TestClient(app), user_repo, order_repo, feature_store


class TestIngestionReliability:
    def test_idempotency_key_prevents_duplicate_orders_and_double_counting(self) -> None:
        client, _user_repo, order_repo, _store = _make_harness()
        headers = {"X-API-Key": "secret-key", "Idempotency-Key": "idem-001"}
        payload = {"user_id": "u_idem", "restaurant_id": "r_pizza", "order_value": 60.0}

        first = client.post("/orders", headers=headers, json=payload)
        assert first.status_code == 201
        assert first.json()["idempotent_replay"] is False
        order_id = first.json()["order"]["order_id"]

        second = client.post("/orders", headers=headers, json=payload)
        assert second.status_code == 200
        assert second.headers["Idempotent-Replay"] == "true"
        assert second.json()["idempotent_replay"] is True
        assert second.json()["order"]["order_id"] == order_id

        # Exactly 1 order stored in DB
        assert len(order_repo.list_by_user("u_idem")) == 1

    def test_concurrent_orders_for_same_user_have_zero_lost_updates(self) -> None:
        _client, user_repo, order_repo, feature_store = _make_harness()
        order_service = OrderService(order_repo=order_repo, feature_store=feature_store)

        def submit(idx: int) -> None:
            order_service.record_order(
                user_id="u_race",
                restaurant_id="r_pizza",
                order_value=float(10 * (idx + 1)),  # 10, 20, ..., 100 -> avg = 55.0
                idempotency_key=f"race-key-{idx}",
            )

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(submit, range(10)))

        stored_user = user_repo.get_by_id("u_race")
        assert stored_user is not None
        assert len(order_repo.list_by_user("u_race")) == 10
        assert stored_user.avg_ticket == 55.0
        assert stored_user.version == 10

    def test_redis_version_monotonicity_rejects_stale_overwrites(self) -> None:
        store = RedisFeatureStore(client=_InMemoryRedis())
        newer = User(user_id="u_v", avg_ticket=90.0, preferred_cuisine="japanese", version=5)
        stale = User(user_id="u_v", avg_ticket=30.0, preferred_cuisine="pizza", version=4)

        store.set_user_features(newer)
        store.set_user_features(stale)

        cached = store.get_user_features("u_v")
        assert cached == newer

    def test_redis_outage_degrades_gracefully_without_500(self) -> None:
        client, _user_repo, _order_repo, _store = _make_harness(redis_client=_FailingRedis())

        # Write succeeds even when Redis is down
        order_resp = client.post(
            "/orders",
            headers={"X-API-Key": "secret-key", "Idempotency-Key": "resilience-1"},
            json={"user_id": "u_resilient", "restaurant_id": "r_pizza", "order_value": 50.0},
        )
        assert order_resp.status_code == 201

        # Read falls back cleanly to PostgreSQL when Redis is down
        rec_resp = client.post(
            "/recommend",
            json={"user_id": "u_resilient", "hour_of_day": 20, "day_of_week": 4, "top_k": 2},
        )
        assert rec_resp.status_code == 200
        assert len(rec_resp.json()["recommendations"]) == 2

    def test_security_api_key_rate_limit_batch_and_observability(self) -> None:
        client, _user_repo, _order_repo, _store = _make_harness(
            api_key="secret-key",
            rate_limit_per_minute=5,
        )

        # Missing API key -> 401
        unauth = client.post(
            "/orders",
            headers={"Idempotency-Key": "k-1"},
            json={"user_id": "u_sec", "restaurant_id": "r_pizza", "order_value": 40.0},
        )
        assert unauth.status_code == 401
        assert "X-Request-ID" in unauth.headers

        # Batch ingestion with duplicate key inside batch
        batch_resp = client.post(
            "/ingest/orders",
            headers={"X-API-Key": "secret-key", "X-Request-ID": "trace-abc-123"},
            json={
                "orders": [
                    {
                        "user_id": "u_batch",
                        "restaurant_id": "r_pizza",
                        "order_value": 40.0,
                        "idempotency_key": "b-1",
                    },
                    {
                        "user_id": "u_batch",
                        "restaurant_id": "r_pizza",
                        "order_value": 40.0,
                        "idempotency_key": "b-1",
                    },
                ]
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.headers["X-Request-ID"] == "trace-abc-123"
        assert batch_resp.json()["created_count"] == 1
        assert batch_resp.json()["replay_count"] == 1

        # Prometheus /metrics endpoint is exposed and bypasses rate limit
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "recsys_http_requests_total" in metrics_resp.text
        assert "recsys_orders_ingested_total" in metrics_resp.text

        # Trigger 429 rate limit
        statuses = [
            client.get("/users", headers={"X-API-Key": "secret-key"}).status_code for _ in range(6)
        ]
        assert 429 in statuses
