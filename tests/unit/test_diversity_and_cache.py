"""Unit tests for MMR diversity re-ranking and FeatureStore cache eviction."""

from food_recsys.application.diversity import apply_mmr_reranking
from food_recsys.domain.entities import Recommendation, Restaurant, User
from food_recsys.infrastructure.storage.redis_feature_store import RedisFeatureStore


def _make_restaurant(
    restaurant_id: str,
    cuisine: str,
    price_tier: int = 2,
) -> Restaurant:
    return Restaurant(
        restaurant_id=restaurant_id,
        name=f"Place {restaurant_id}",
        cuisine=cuisine,
        price_tier=price_tier,
        rating=4.5,
        avg_delivery_min=30,
        open_hour=0,
        close_hour=23,
    )


class _DictRedis:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self._data[name] = value
        return True

    def get(self, name: str) -> str | None:
        return self._data.get(name)

    def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self._data:
                del self._data[name]
                removed += 1
        return removed


class TestMmrDiversityReranking:
    def test_zero_lambda_and_no_cap_preserves_exact_order(self) -> None:
        candidates = [
            Recommendation(restaurant=_make_restaurant("r1", "produce"), score=0.95),
            Recommendation(restaurant=_make_restaurant("r2", "produce"), score=0.90),
            Recommendation(restaurant=_make_restaurant("r3", "bakery"), score=0.85),
            Recommendation(restaurant=_make_restaurant("r4", "produce"), score=0.80),
        ]
        result = apply_mmr_reranking(
            candidates=candidates,
            top_k=3,
            diversity_lambda=0.0,
            max_per_category=None,
        )
        assert [r.restaurant.restaurant_id for r in result] == ["r1", "r2", "r3"]

    def test_high_lambda_promotes_diverse_categories_over_bubble(self) -> None:
        candidates = [
            Recommendation(restaurant=_make_restaurant("r1", "produce"), score=0.95),
            Recommendation(restaurant=_make_restaurant("r2", "produce"), score=0.93),
            Recommendation(restaurant=_make_restaurant("r3", "produce"), score=0.91),
            Recommendation(restaurant=_make_restaurant("r4", "bakery"), score=0.84),
            Recommendation(restaurant=_make_restaurant("r5", "beverages"), score=0.82),
        ]
        result = apply_mmr_reranking(
            candidates=candidates,
            top_k=3,
            diversity_lambda=0.75,
            max_per_category=None,
        )
        cuisines = [r.restaurant.cuisine for r in result]
        assert result[0].restaurant.restaurant_id == "r1"
        assert len(set(cuisines)) == 3

    def test_max_per_category_caps_repeated_cuisines(self) -> None:
        candidates = [
            Recommendation(restaurant=_make_restaurant("r1", "produce"), score=0.95),
            Recommendation(restaurant=_make_restaurant("r2", "produce"), score=0.94),
            Recommendation(restaurant=_make_restaurant("r3", "produce"), score=0.93),
            Recommendation(restaurant=_make_restaurant("r4", "dairy"), score=0.70),
            Recommendation(restaurant=_make_restaurant("r5", "snacks"), score=0.65),
        ]
        result = apply_mmr_reranking(
            candidates=candidates,
            top_k=3,
            diversity_lambda=0.0,
            max_per_category=1,
        )
        cuisines = [r.restaurant.cuisine for r in result]
        assert cuisines == ["produce", "dairy", "snacks"]


class TestRedisFeatureStoreEviction:
    def test_delete_user_features_evicts_cached_key_and_reports_status(self) -> None:
        store = RedisFeatureStore(client=_DictRedis())
        user = User(user_id="u_cache_1", avg_ticket=65.0, preferred_cuisine="sushi")
        store.set_user_features(user)
        assert store.get_user_features("u_cache_1") is not None

        assert store.delete_user_features("u_cache_1") is True
        assert store.get_user_features("u_cache_1") is None
        assert store.delete_user_features("u_cache_1") is False
