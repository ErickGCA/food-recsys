"""Redis online Feature Store adapter implementing domain.ports.FeatureStore."""

from typing import Protocol

from redis import Redis

from food_recsys.domain.entities import User


class _RedisClientProtocol(Protocol):
    """Minimal subset of redis.Redis used by RedisFeatureStore (aids unit testing)."""

    def set(self, name: str, value: str, ex: int | None = None) -> object: ...

    def get(self, name: str) -> str | bytes | None: ...


class RedisFeatureStore:
    """Stores and retrieves low-latency user features in Redis with TTL."""

    def __init__(
        self,
        client: _RedisClientProtocol,
        ttl_seconds: int = 3600,
        key_prefix: str = "user:features",
    ) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._key_prefix = key_prefix

    @classmethod
    def from_url(cls, redis_url: str, ttl_seconds: int = 3600) -> "RedisFeatureStore":
        client: Redis = Redis.from_url(redis_url, decode_responses=True)
        return cls(client=client, ttl_seconds=ttl_seconds)

    def set_user_features(self, user: User) -> None:
        key = self._make_key(user.user_id)
        self._client.set(key, user.model_dump_json(), ex=self._ttl_seconds)

    def get_user_features(self, user_id: str) -> User | None:
        raw = self._client.get(self._make_key(user_id))
        if raw is None:
            return None
        payload = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return User.model_validate_json(payload)

    def _make_key(self, user_id: str) -> str:
        return f"{self._key_prefix}:{user_id}"
