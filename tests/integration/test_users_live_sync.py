"""Regression test for live GET /users hydration after online orders (dbd0481)."""

from collections.abc import Sequence
from typing import cast

from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from food_recsys.api.app import create_app
from food_recsys.api.main import _LocalDictRedis, _RuntimeContainer
from food_recsys.application.order_service import OrderService
from food_recsys.application.recommend_service import RecommendService
from food_recsys.application.sample_user_service import SampleUserService
from food_recsys.domain.entities import Restaurant, User
from food_recsys.infrastructure.ml.query_encoder import PyTorchUserQueryEncoder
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


def test_get_users_reflects_updated_avg_ticket_after_order() -> None:
    """Given a seeded sample user, when POST /orders runs, then GET /users returns updated stats."""
    engine = create_db_engine("sqlite:///:memory:")
    init_schema(engine)
    user_repo = PostgresUserRepository(engine)
    rest_repo = PostgresRestaurantRepository(engine)
    order_repo = PostgresOrderRepository(engine)
    feature_store = RedisFeatureStore(client=_LocalDictRedis())

    seeded_user = User(user_id="u_sync_1", avg_ticket=30.0, preferred_cuisine="pizza")
    rest = Restaurant(
        restaurant_id="r_sushi_1",
        name="Sushi Lab",
        cuisine="japanese",
        price_tier=3,
        rating=4.8,
        avg_delivery_min=25,
        open_hour=0,
        close_hour=23,
    )
    user_repo.upsert_many([seeded_user])
    rest_repo.upsert_many([rest])

    order_service = OrderService(order_repo=order_repo, feature_store=feature_store)
    container = _RuntimeContainer(
        service=cast(RecommendService, None),
        order_service=order_service,
        query_encoder=cast(PyTorchUserQueryEncoder, None),
        ranker=None,
        user_repo=user_repo,
        feature_store=feature_store,
        sample_user_service=SampleUserService(
            feature_store=feature_store,
            user_repo=user_repo,
            fallback_users=[seeded_user],
        ),
        pca=None,
        embeddings_2d=[],
        epoch_snapshots=[],
        logq_ab=None,
    )

    app = create_app(
        service_provider=lambda: container.service,
        users_provider=container.list_live_sample_users,
        order_service_provider=lambda: container.order_service,
        api_key="test-key",
    )
    client = TestClient(app)

    order_resp = client.post(
        "/orders",
        headers={"X-API-Key": "test-key", "Idempotency-Key": "idem-sync-1"},
        json={"user_id": "u_sync_1", "restaurant_id": "r_sushi_1", "order_value": 80.0},
    )
    assert order_resp.status_code == 201
    assert order_resp.json()["updated_user"]["avg_ticket"] == 80.0

    users_resp = client.get("/users")
    assert users_resp.status_code == 200
    users = users_resp.json()
    assert len(users) == 1
    assert users[0]["user_id"] == "u_sync_1"
    assert users[0]["avg_ticket"] == 80.0
    assert users[0]["preferred_cuisine"] == "japanese"


class _UnavailableRedisClient:
    """Stub Redis client simulating a complete Redis outage."""

    def set(self, name: str, value: str, ex: int | None = None) -> object:
        raise RedisConnectionError("redis unavailable")

    def get(self, name: str) -> str | bytes | None:
        raise RedisConnectionError("redis unavailable")

    def mget(self, keys: Sequence[str]) -> list[str | bytes | None]:
        raise RedisConnectionError("redis unavailable")


def test_get_users_falls_back_to_repo_and_startup_sample_on_redis_outage() -> None:
    """Given an unavailable Redis, GET /users falls back to repo, then startup sample."""
    engine = create_db_engine("sqlite:///:memory:")
    init_schema(engine)
    user_repo = PostgresUserRepository(engine)
    order_repo = PostgresOrderRepository(engine)
    feature_store = RedisFeatureStore(client=_UnavailableRedisClient())

    persisted_user = User(user_id="u_db_1", avg_ticket=95.0, preferred_cuisine="brazilian")
    user_repo.upsert_many([persisted_user])

    order_service = OrderService(order_repo=order_repo, feature_store=feature_store)
    container = _RuntimeContainer(
        service=cast(RecommendService, None),
        order_service=order_service,
        query_encoder=cast(PyTorchUserQueryEncoder, None),
        ranker=None,
        user_repo=user_repo,
        feature_store=feature_store,
        sample_user_service=SampleUserService(
            feature_store=feature_store,
            user_repo=user_repo,
            fallback_users=[
                User(
                    user_id="u_db_1",
                    avg_ticket=30.0,
                    preferred_cuisine="pizza",
                ),
                User(
                    user_id="u_startup_only",
                    avg_ticket=42.5,
                    preferred_cuisine="mexican",
                ),
            ],
        ),
        pca=None,
        embeddings_2d=[],
        epoch_snapshots=[],
        logq_ab=None,
    )

    app = create_app(
        service_provider=lambda: container.service,
        users_provider=container.list_live_sample_users,
        order_service_provider=lambda: container.order_service,
    )
    client = TestClient(app)

    resp = client.get("/users")
    assert resp.status_code == 200
    users = resp.json()
    assert len(users) == 2

    # u_db_1 hydrated from PostgreSQL/SQLite repository despite Redis outage
    assert users[0]["user_id"] == "u_db_1"
    assert users[0]["avg_ticket"] == 95.0
    assert users[0]["preferred_cuisine"] == "brazilian"

    # u_startup_only not in Redis or DB -> falls back to startup sample
    assert users[1]["user_id"] == "u_startup_only"
    assert users[1]["avg_ticket"] == 42.5
    assert users[1]["preferred_cuisine"] == "mexican"


class _SpyRedisClient(_LocalDictRedis):
    """In-memory Redis client that records single-key vs batch read counts."""

    def __init__(self) -> None:
        super().__init__()
        self.get_calls = 0
        self.mget_calls = 0

    def get(self, name: str) -> str | None:
        self.get_calls += 1
        return super().get(name)

    def mget(self, keys: Sequence[str]) -> list[str | None]:
        self.mget_calls += 1
        return super().mget(keys)


def test_get_users_uses_single_batch_lookup_for_cache_and_repo() -> None:
    """Given multiple sample users, GET /users batches Redis MGET and DB IN queries."""
    engine = create_db_engine("sqlite:///:memory:")
    init_schema(engine)
    user_repo = PostgresUserRepository(engine)
    order_repo = PostgresOrderRepository(engine)
    spy_redis = _SpyRedisClient()
    feature_store = RedisFeatureStore(client=spy_redis)

    cached_user = User(user_id="u_batch_1", avg_ticket=110.0, preferred_cuisine="japanese")
    db_user = User(user_id="u_batch_2", avg_ticket=75.0, preferred_cuisine="italian")
    feature_store.set_user_features(cached_user)
    user_repo.upsert_many([cached_user, db_user])

    # Reset spy counters after setup writes
    spy_redis.get_calls = 0
    spy_redis.mget_calls = 0

    order_service = OrderService(order_repo=order_repo, feature_store=feature_store)
    container = _RuntimeContainer(
        service=cast(RecommendService, None),
        order_service=order_service,
        query_encoder=cast(PyTorchUserQueryEncoder, None),
        ranker=None,
        user_repo=user_repo,
        feature_store=feature_store,
        sample_user_service=SampleUserService(
            feature_store=feature_store,
            user_repo=user_repo,
            fallback_users=[
                User(user_id="u_batch_1", avg_ticket=20.0, preferred_cuisine="pizza"),
                User(user_id="u_batch_2", avg_ticket=25.0, preferred_cuisine="burger"),
                User(user_id="u_batch_3", avg_ticket=35.0, preferred_cuisine="thai"),
            ],
        ),
        pca=None,
        embeddings_2d=[],
        epoch_snapshots=[],
        logq_ab=None,
    )

    result = container.list_live_sample_users()
    assert spy_redis.mget_calls == 1
    assert spy_redis.get_calls == 0
    assert [(u.user_id, u.avg_ticket, u.preferred_cuisine) for u in result] == [
        ("u_batch_1", 110.0, "japanese"),
        ("u_batch_2", 75.0, "italian"),
        ("u_batch_3", 35.0, "thai"),
    ]
