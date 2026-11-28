"""Application use case orchestrating two-stage online food recommendations.

Depends strictly on domain entities and Hexagonal Ports (no framework imports).
"""

import time
from dataclasses import dataclass

from food_recsys.domain.entities import Recommendation, User
from food_recsys.domain.ports import (
    CandidateRanker,
    FeatureStore,
    RestaurantRepository,
    UserQueryEncoder,
    UserRepository,
    VectorIndex,
)

DEFAULT_COLD_START_TICKET = 50.0


@dataclass(frozen=True)
class StageTimingsMs:
    """Millisecond latency breakdown across online recommendation stages."""

    user_lookup_ms: float
    user_tower_ms: float
    faiss_search_ms: float
    enrichment_ms: float
    ranking_ms: float
    total_ms: float


@dataclass(frozen=True)
class FunnelSnapshot:
    """Detailed Stage-1 vs. Stage-2 inspection snapshot for learning/debugging."""

    user: User
    stage1_candidates: list[Recommendation]
    filtered_out_count: int
    stage2_ranked: list[Recommendation]
    timings_ms: StageTimingsMs


class RecommendService:
    """Serves Top-K personalized restaurant recommendations (Stage-1 + optional Stage-2)."""

    def __init__(
        self,
        user_repo: UserRepository,
        restaurant_repo: RestaurantRepository,
        feature_store: FeatureStore,
        query_encoder: UserQueryEncoder,
        vector_index: VectorIndex,
        ranker: CandidateRanker | None = None,
    ) -> None:
        self._user_repo = user_repo
        self._restaurant_repo = restaurant_repo
        self._feature_store = feature_store
        self._query_encoder = query_encoder
        self._vector_index = vector_index
        self._ranker = ranker

    def recommend(
        self,
        user_id: str,
        hour_of_day: int,
        day_of_week: int,
        top_k: int = 10,
        only_open: bool = True,
    ) -> list[Recommendation]:
        """Return Top-K ranked recommendations for the given user and meal context."""
        recs, _timings = self.recommend_with_timings(
            user_id=user_id,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            top_k=top_k,
            only_open=only_open,
        )
        return recs

    def recommend_with_timings(
        self,
        user_id: str,
        hour_of_day: int,
        day_of_week: int,
        top_k: int = 10,
        only_open: bool = True,
    ) -> tuple[list[Recommendation], StageTimingsMs]:
        """Retrieve, post-filter, rank, and return per-stage latency timings (ms)."""
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        user = self._resolve_user(user_id)
        user_lookup_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        query_vector = self._query_encoder.encode_user_vector(
            user=user,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
        )
        user_tower_ms = (time.perf_counter() - t1) * 1000.0

        needs_overfetch = only_open or self._ranker is not None
        fetch_k = max(top_k * 5, top_k + 40) if needs_overfetch else top_k

        t2 = time.perf_counter()
        candidates = self._vector_index.search(query_vector=query_vector, top_k=fetch_k)
        faiss_search_ms = (time.perf_counter() - t2) * 1000.0

        if not candidates:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return [], StageTimingsMs(
                user_lookup_ms=round(user_lookup_ms, 3),
                user_tower_ms=round(user_tower_ms, 3),
                faiss_search_ms=round(faiss_search_ms, 3),
                enrichment_ms=0.0,
                ranking_ms=0.0,
                total_ms=round(total_ms, 3),
            )

        t3 = time.perf_counter()
        candidate_ids = [item_id for item_id, _score in candidates]
        restaurants = self._restaurant_repo.get_by_ids(candidate_ids)
        restaurants_by_id = {r.restaurant_id: r for r in restaurants}

        filtered: list[Recommendation] = []
        pool_limit = max(top_k * 5, 50) if self._ranker is not None else top_k
        for item_id, score in candidates:
            restaurant = restaurants_by_id.get(item_id)
            if restaurant is None:
                continue
            if only_open and not restaurant.is_open_at(hour_of_day):
                continue
            filtered.append(Recommendation(restaurant=restaurant, score=score))
            if len(filtered) >= pool_limit:
                break
        enrichment_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        if self._ranker is not None and filtered:
            ranked = self._ranker.rank(
                user=user,
                candidates=filtered,
                hour_of_day=hour_of_day,
                day_of_week=day_of_week,
            )[:top_k]
        else:
            ranked = filtered[:top_k]
        ranking_ms = (time.perf_counter() - t4) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return ranked, StageTimingsMs(
            user_lookup_ms=round(user_lookup_ms, 3),
            user_tower_ms=round(user_tower_ms, 3),
            faiss_search_ms=round(faiss_search_ms, 3),
            enrichment_ms=round(enrichment_ms, 3),
            ranking_ms=round(ranking_ms, 3),
            total_ms=round(total_ms, 3),
        )

    def inspect_funnel(
        self,
        user_id: str,
        hour_of_day: int,
        day_of_week: int,
        top_k: int = 10,
        only_open: bool = True,
    ) -> FunnelSnapshot:
        """Execute the full funnel and return Stage-1, filter count, and Stage-2 results."""
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        user = self._resolve_user(user_id)
        user_lookup_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        query_vector = self._query_encoder.encode_user_vector(
            user=user,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
        )
        user_tower_ms = (time.perf_counter() - t1) * 1000.0

        fetch_k = max(top_k * 5, top_k + 40)
        t2 = time.perf_counter()
        raw_candidates = self._vector_index.search(query_vector=query_vector, top_k=fetch_k)
        faiss_search_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        candidate_ids = [item_id for item_id, _score in raw_candidates]
        restaurants = self._restaurant_repo.get_by_ids(candidate_ids)
        restaurants_by_id = {r.restaurant_id: r for r in restaurants}

        filtered: list[Recommendation] = []
        filtered_out_count = 0
        for item_id, score in raw_candidates:
            restaurant = restaurants_by_id.get(item_id)
            if restaurant is None:
                continue
            if only_open and not restaurant.is_open_at(hour_of_day):
                filtered_out_count += 1
                continue
            filtered.append(Recommendation(restaurant=restaurant, score=score))
        enrichment_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        pool = filtered[: max(top_k * 5, 50)]
        if self._ranker is not None and pool:
            stage2 = self._ranker.rank(
                user=user,
                candidates=pool,
                hour_of_day=hour_of_day,
                day_of_week=day_of_week,
            )[:top_k]
        else:
            stage2 = pool[:top_k]
        ranking_ms = (time.perf_counter() - t4) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return FunnelSnapshot(
            user=user,
            stage1_candidates=filtered[:top_k],
            filtered_out_count=filtered_out_count,
            stage2_ranked=stage2,
            timings_ms=StageTimingsMs(
                user_lookup_ms=round(user_lookup_ms, 3),
                user_tower_ms=round(user_tower_ms, 3),
                faiss_search_ms=round(faiss_search_ms, 3),
                enrichment_ms=round(enrichment_ms, 3),
                ranking_ms=round(ranking_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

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
