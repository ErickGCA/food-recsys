"""Unit tests for SampleUserService (hexagonal application layer)."""

from collections.abc import Sequence

from food_recsys.application.sample_user_service import SampleUserService
from food_recsys.domain.entities import User


class _StubFeatureStore:
    def __init__(self, cached: dict[str, User]) -> None:
        self._cached = cached
        self.batch_calls: list[list[str]] = []

    def set_user_features(self, user: User) -> None:
        self._cached[user.user_id] = user

    def get_user_features(self, user_id: str) -> User | None:
        return self._cached.get(user_id)

    def get_many_user_features(self, user_ids: Sequence[str]) -> dict[str, User]:
        self.batch_calls.append(list(user_ids))
        return {uid: self._cached[uid] for uid in user_ids if uid in self._cached}

    def delete_user_features(self, user_id: str) -> bool:
        return self._cached.pop(user_id, None) is not None


class _StubUserRepo:
    def __init__(self, users: dict[str, User]) -> None:
        self._users = users
        self.batch_calls: list[list[str]] = []

    def upsert_many(self, users: Sequence[User]) -> None:
        for u in users:
            self._users[u.user_id] = u

    def get_by_id(self, user_id: str) -> User | None:
        return self._users.get(user_id)

    def get_by_ids(self, user_ids: Sequence[str]) -> list[User]:
        self.batch_calls.append(list(user_ids))
        return [self._users[uid] for uid in user_ids if uid in self._users]


def test_sample_user_service_prefers_cache_then_repo_then_fallback() -> None:
    """Given mixed cache hits, DB hits, and misses, resolves in one batch per store."""
    fallback = [
        User(user_id="u1", avg_ticket=10.0, preferred_cuisine="pizza"),
        User(user_id="u2", avg_ticket=20.0, preferred_cuisine="burger"),
        User(user_id="u3", avg_ticket=30.0, preferred_cuisine="thai"),
    ]
    store = _StubFeatureStore(
        cached={"u1": User(user_id="u1", avg_ticket=99.0, preferred_cuisine="sushi")}
    )
    repo = _StubUserRepo(
        users={
            "u1": User(user_id="u1", avg_ticket=50.0, preferred_cuisine="stale"),
            "u2": User(user_id="u2", avg_ticket=77.0, preferred_cuisine="italian"),
        }
    )

    service = SampleUserService(feature_store=store, user_repo=repo, fallback_users=fallback)
    result = service.list_live_users()

    assert store.batch_calls == [["u1", "u2", "u3"]]
    assert repo.batch_calls == [["u2", "u3"]]
    assert [(u.user_id, u.avg_ticket, u.preferred_cuisine) for u in result] == [
        ("u1", 99.0, "sushi"),
        ("u2", 77.0, "italian"),
        ("u3", 30.0, "thai"),
    ]


def test_sample_user_service_skips_repo_when_all_cached() -> None:
    """Given all sample users present in cache, skips UserRepository completely."""
    fallback = [User(user_id="u1", avg_ticket=10.0, preferred_cuisine="pizza")]
    store = _StubFeatureStore(
        cached={"u1": User(user_id="u1", avg_ticket=42.0, preferred_cuisine="ramen")}
    )
    repo = _StubUserRepo(users={})

    service = SampleUserService(feature_store=store, user_repo=repo, fallback_users=fallback)
    result = service.list_live_users()

    assert len(result) == 1
    assert result[0].avg_ticket == 42.0
    assert repo.batch_calls == []


def test_sample_user_service_handles_empty_fallback() -> None:
    """Given no fallback users, returns empty list without calling stores."""
    store = _StubFeatureStore(cached={})
    repo = _StubUserRepo(users={})

    service = SampleUserService(feature_store=store, user_repo=repo, fallback_users=[])
    assert service.list_live_users() == []
    assert store.batch_calls == []
    assert repo.batch_calls == []
