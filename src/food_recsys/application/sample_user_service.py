"""Application service for hydrating sample users from cache and persistence."""

from collections.abc import Sequence

from food_recsys.domain.entities import User
from food_recsys.domain.ports import FeatureStore, UserRepository


class SampleUserService:
    """Hydrates a fixed list of demo users with live Redis/PostgreSQL state.

    Performs at most one batch read against the online FeatureStore and one batch
    read against the UserRepository for cache misses, falling back to the startup
    snapshot when a user is absent from both stores.
    """

    def __init__(
        self,
        feature_store: FeatureStore,
        user_repo: UserRepository,
        fallback_users: Sequence[User],
    ) -> None:
        self._feature_store = feature_store
        self._user_repo = user_repo
        self._fallback_users = list(fallback_users)

    def list_live_users(self) -> list[User]:
        """Return sample users in their original order with the freshest features."""
        if not self._fallback_users:
            return []

        user_ids = [u.user_id for u in self._fallback_users]
        cached = self._feature_store.get_many_user_features(user_ids)
        missing_ids = [uid for uid in user_ids if uid not in cached]
        persisted = (
            {u.user_id: u for u in self._user_repo.get_by_ids(missing_ids)} if missing_ids else {}
        )

        return [
            cached.get(fallback.user_id) or persisted.get(fallback.user_id) or fallback
            for fallback in self._fallback_users
        ]
