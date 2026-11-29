"""Resilient, version-safe Redis online Feature Store and Rate Limiter."""

import json
import logging
from collections.abc import Sequence
from typing import Protocol

from redis import Redis
from redis.exceptions import RedisError

from food_recsys.domain.entities import User

logger = logging.getLogger(__name__)

# Atomic Lua script: only overwrite cached user features if new_version >= cached_version
_VERSIONED_SET_LUA = """
local current = redis.call('GET', KEYS[1])
if current then
    local ok, decoded = pcall(cjson.decode, current)
    if ok and decoded and decoded['version'] then
        if tonumber(decoded['version']) > tonumber(ARGV[2]) then
            return 0
        end
    end
end
redis.call('SET', KEYS[1], ARGV[1], 'EX', tonumber(ARGV[3]))
return 1
"""


class _RedisClientProtocol(Protocol):
    """Minimal subset of redis.Redis used by RedisFeatureStore (aids unit testing)."""

    def set(self, name: str, value: str, ex: int | None = None) -> object: ...

    def get(self, name: str) -> str | bytes | None: ...


class RedisFeatureStore:
    """Stores and retrieves low-latency user features in Redis with version monotonicity.

    Degrades gracefully on RedisError: returns None on reads (falling back to
    PostgreSQL) and logs a warning on writes instead of raising HTTP 500.
    """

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
        client: Redis = Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
        return cls(client=client, ttl_seconds=ttl_seconds)

    def set_user_features(self, user: User) -> None:
        key = self._make_key(user.user_id)
        payload = user.model_dump_json()
        try:
            if isinstance(self._client, Redis):
                self._client.eval(
                    _VERSIONED_SET_LUA,
                    1,
                    key,
                    payload,
                    str(user.version),
                    str(self._ttl_seconds),
                )
            else:
                # Fallback monotonic version guard for lightweight in-memory test clients
                existing_raw = self._client.get(key)
                if existing_raw is not None:
                    raw_str = (
                        existing_raw.decode("utf-8")
                        if isinstance(existing_raw, bytes)
                        else existing_raw
                    )
                    existing_ver = int(json.loads(raw_str).get("version", 0))
                    if existing_ver > user.version:
                        return
                self._client.set(key, payload, ex=self._ttl_seconds)
        except RedisError as exc:
            logger.warning(
                "redis_write_failed",
                extra={"user_id": user.user_id, "error": str(exc)},
            )

    def get_user_features(self, user_id: str) -> User | None:
        try:
            raw = self._client.get(self._make_key(user_id))
        except RedisError as exc:
            logger.warning(
                "redis_read_failed",
                extra={"user_id": user_id, "error": str(exc)},
            )
            return None

        if raw is None:
            return None
        payload = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return User.model_validate_json(payload)

    def get_many_user_features(self, user_ids: Sequence[str]) -> dict[str, User]:
        """Fetch multiple user feature records in a single Redis MGET round trip."""
        if not user_ids:
            return {}
        keys = [self._make_key(uid) for uid in user_ids]
        mget_fn = getattr(self._client, "mget", None)
        try:
            raw_values: Sequence[str | bytes | None] = (
                mget_fn(keys) if callable(mget_fn) else [self._client.get(k) for k in keys]
            )
        except RedisError as exc:
            logger.warning(
                "redis_batch_read_failed",
                extra={"user_count": len(user_ids), "error": str(exc)},
            )
            return {}

        result: dict[str, User] = {}
        for uid, raw in zip(user_ids, raw_values, strict=False):
            if raw is None:
                continue
            payload = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            result[uid] = User.model_validate_json(payload)
        return result

    def delete_user_features(self, user_id: str) -> bool:
        """Evict a user's cached features from Redis (returns True if key existed)."""
        delete_fn = getattr(self._client, "delete", None)
        if delete_fn is None:
            return False
        try:
            removed = int(delete_fn(self._make_key(user_id)))
            return removed > 0
        except RedisError as exc:
            logger.warning(
                "redis_delete_failed",
                extra={"user_id": user_id, "error": str(exc)},
            )
            return False

    def _make_key(self, user_id: str) -> str:
        return f"{self._key_prefix}:{user_id}"
