"""Unit tests for PostgreSQL repositories, Redis feature store, and RecommendService."""

from food_recsys.application.recommend_service import RecommendService
from food_recsys.domain.entities import Restaurant, User
from food_recsys.domain.ports import FeatureStore, RestaurantRepository, UserRepository
from food_recsys.infrastructure.storage.postgres_models import (
    create_db_engine,
    init_schema,
)
from food_recsys.infrastructure.storage.postgres_repositories import (
    PostgresRestaurantRepository,
    PostgresUserRepository,
)
from food_recsys.infrastructure.storage.redis_feature_store import RedisFeatureStore
from food_recsys.infrastructure.vector_db.faiss_index import FaissVectorIndex


class _InMemoryRedisClient:
    """Lightweight fake Redis client for container-free unit tests."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self.store[name] = value
        self.ttls[name] = ex
        return True

    def get(self, name: str) -> str | None:
        return self.store.get(name)


class _StubQueryEncoder:
    def encode_user_vector(
        self,
        user: User,
        hour_of_day: int,
        day_of_week: int,
    ) -> list[float]:
        if user.preferred_cuisine == "japanese":
            return [0.0, 1.0]
        return [1.0, 0.0]


class TestStorageAdapters:
    def test_postgres_repositories_upsert_and_preserve_order(self) -> None:
        engine = create_db_engine("sqlite:///:memory:")
        init_schema(engine)

        user_repo = PostgresUserRepository(engine)
        rest_repo = PostgresRestaurantRepository(engine)
        assert isinstance(user_repo, UserRepository)
        assert isinstance(rest_repo, RestaurantRepository)

        u1 = User(user_id="u_1", avg_ticket=50.0, preferred_cuisine="pizza")
        user_repo.upsert_many([u1])
        assert user_repo.get_by_id("u_1") == u1
        assert user_repo.get_by_id("missing") is None

        r1 = Restaurant(
            restaurant_id="r_1",
            name="Pizzaria",
            cuisine="pizza",
            price_tier=2,
            rating=4.5,
            avg_delivery_min=30,
        )
        r2 = Restaurant(
            restaurant_id="r_2",
            name="Sushi",
            cuisine="japanese",
            price_tier=3,
            rating=4.8,
            avg_delivery_min=40,
        )
        rest_repo.upsert_many([r1, r2])

        ordered = rest_repo.get_by_ids(["r_2", "r_1"])
        assert [r.restaurant_id for r in ordered] == ["r_2", "r_1"]
        assert len(rest_repo.list_all()) == 2

    def test_redis_feature_store_sets_ttl_and_deserializes(self) -> None:
        fake_redis = _InMemoryRedisClient()
        store = RedisFeatureStore(client=fake_redis, ttl_seconds=900)
        assert isinstance(store, FeatureStore)

        user = User(user_id="u_42", avg_ticket=72.5, preferred_cuisine="japanese")
        store.set_user_features(user)

        assert store.get_user_features("u_42") == user
        assert fake_redis.ttls["user:features:u_42"] == 900
        assert store.get_user_features("unknown") is None


class TestRecommendService:
    def test_warms_redis_on_cache_miss_and_handles_cold_start(self) -> None:
        engine = create_db_engine("sqlite:///:memory:")
        init_schema(engine)
        user_repo = PostgresUserRepository(engine)
        rest_repo = PostgresRestaurantRepository(engine)
        fake_redis = _InMemoryRedisClient()
        feature_store = RedisFeatureStore(client=fake_redis)

        user_repo.upsert_many([User(user_id="u_jp", avg_ticket=85.0, preferred_cuisine="japanese")])
        rest_repo.upsert_many(
            [
                Restaurant(
                    restaurant_id="r_pizza",
                    name="Pizzaria",
                    cuisine="pizza",
                    price_tier=2,
                    rating=4.6,
                    avg_delivery_min=25,
                ),
                Restaurant(
                    restaurant_id="r_sushi",
                    name="Sushi Zen",
                    cuisine="japanese",
                    price_tier=3,
                    rating=4.9,
                    avg_delivery_min=35,
                ),
            ]
        )

        index = FaissVectorIndex(dimension=2)
        index.add(["r_pizza", "r_sushi"], [[1.0, 0.0], [0.0, 1.0]])

        service = RecommendService(
            user_repo=user_repo,
            restaurant_repo=rest_repo,
            feature_store=feature_store,
            query_encoder=_StubQueryEncoder(),
            vector_index=index,
        )

        # Given u_jp is not yet in Redis (cache miss), When recommending
        recs = service.recommend(user_id="u_jp", hour_of_day=20, day_of_week=4, top_k=2)

        # Then top recommendation is Sushi Zen AND Redis cache is warmed
        assert recs[0].restaurant.restaurant_id == "r_sushi"
        assert feature_store.get_user_features("u_jp") is not None

        # Given an unseen cold-start user, When recommending, Then fallback works without error
        cold_recs = service.recommend(user_id="u_brand_new", hour_of_day=12, day_of_week=2, top_k=1)
        assert len(cold_recs) == 1
        assert cold_recs[0].restaurant.restaurant_id == "r_pizza"

    def test_post_filters_closed_restaurants_by_hour(self) -> None:
        engine = create_db_engine("sqlite:///:memory:")
        init_schema(engine)
        user_repo = PostgresUserRepository(engine)
        rest_repo = PostgresRestaurantRepository(engine)
        feature_store = RedisFeatureStore(client=_InMemoryRedisClient())

        rest_repo.upsert_many(
            [
                Restaurant(
                    restaurant_id="r_bakery",
                    name="Padoca",
                    cuisine="bakery",
                    price_tier=1,
                    rating=4.8,
                    avg_delivery_min=20,
                    open_hour=6,
                    close_hour=19,
                ),
                Restaurant(
                    restaurant_id="r_burger",
                    name="Night Burger",
                    cuisine="burger",
                    price_tier=2,
                    rating=4.5,
                    avg_delivery_min=30,
                    open_hour=11,
                    close_hour=3,
                ),
            ]
        )

        # Bakery has higher cosine score (1.0) than Burger (0.8), but is CLOSED at 01:00
        index = FaissVectorIndex(dimension=2)
        index.add(["r_bakery", "r_burger"], [[1.0, 0.0], [0.8, 0.6]])

        service = RecommendService(
            user_repo=user_repo,
            restaurant_repo=rest_repo,
            feature_store=feature_store,
            query_encoder=_StubQueryEncoder(),
            vector_index=index,
        )

        recs = service.recommend(user_id="u_any", hour_of_day=1, day_of_week=5, top_k=5)
        assert [r.restaurant.restaurant_id for r in recs] == ["r_burger"]
