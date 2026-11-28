"""Application use case orchestrating online food recommendations.

Depends strictly on domain entities and Hexagonal Ports (no framework imports).
"""

from food_recsys.domain.entities import Recommendation, User
from food_recsys.domain.ports import (
    FeatureStore,
    RestaurantRepository,
    UserQueryEncoder,
    UserRepository,
    VectorIndex,
)

DEFAULT_COLD_START_TICKET = 50.0


class RecommendService:
    """Serves Top-K personalized restaurant recommendations for a user + meal context."""

    def __init__(
        self,
        user_repo: UserRepository,
        restaurant_repo: RestaurantRepository,
        feature_store: FeatureStore,
        query_encoder: UserQueryEncoder,
        vector_index: VectorIndex,
    ) -> None:
        self._user_repo = user_repo
        self._restaurant_repo = restaurant_repo
        self._feature_store = feature_store
        self._query_encoder = query_encoder
        self._vector_index = vector_index

    def recommend(
        self,
        user_id: str,
        hour_of_day: int,
        day_of_week: int,
        top_k: int = 10,
    ) -> list[Recommendation]:
        """Retrieve and enrich Top-K restaurants for the given user and meal time.

        Flow:
        1. Read user features from online FeatureStore (Redis).
        2. On cache miss, load from UserRepository (PostgreSQL) and warm the cache.
        3. If user does not exist (cold start), build a default profile.
        4. Encode (user + hour + day) into an L2-normalized query vector.
        5. Query VectorIndex (FAISS) for Top-K candidate restaurant IDs.
        6. Enrich candidate IDs with catalog metadata from RestaurantRepository.
        """
        user = self._resolve_user(user_id)
        query_vector = self._query_encoder.encode_user_vector(
            user=user,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
        )
        candidates = self._vector_index.search(query_vector=query_vector, top_k=top_k)
        if not candidates:
            return []

        candidate_ids = [item_id for item_id, _score in candidates]
        restaurants = self._restaurant_repo.get_by_ids(candidate_ids)
        restaurants_by_id = {r.restaurant_id: r for r in restaurants}

        recommendations: list[Recommendation] = []
        for item_id, score in candidates:
            restaurant = restaurants_by_id.get(item_id)
            if restaurant is not None:
                recommendations.append(Recommendation(restaurant=restaurant, score=score))
        return recommendations

    def _resolve_user(self, user_id: str) -> User:
        cached = self._feature_store.get_user_features(user_id)
        if cached is not None:
            return cached

        stored = self._user_repo.get_by_id(user_id)
        if stored is not None:
            self._feature_store.set_user_features(stored)
            return stored

        return User(
            user_id=user_id,
            avg_ticket=DEFAULT_COLD_START_TICKET,
            preferred_cuisine="unknown",
        )
