"""Hexagonal Ports (typing.Protocol) defining infrastructure boundaries.

Application services depend ONLY on these protocols, never on concrete
PostgreSQL, Redis, FAISS, PyTorch, or dataset implementations.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from food_recsys.domain.entities import (
    DatasetBundle,
    Order,
    OrderIngestionResult,
    Recommendation,
    Restaurant,
    User,
)


@runtime_checkable
class DatasetSource(Protocol):
    """Loads or generates canonical users, restaurants, and order interactions."""

    def load(self) -> DatasetBundle: ...


@runtime_checkable
class UserRepository(Protocol):
    """Operational persistence port for User metadata (e.g., PostgreSQL)."""

    def upsert_many(self, users: Sequence[User]) -> None: ...

    def get_by_id(self, user_id: str) -> User | None: ...

    def get_by_ids(self, user_ids: Sequence[str]) -> list[User]: ...


@runtime_checkable
class RestaurantRepository(Protocol):
    """Operational persistence port for Restaurant catalog metadata (e.g., PostgreSQL)."""

    def upsert_many(self, restaurants: Sequence[Restaurant]) -> None: ...

    def get_by_ids(self, restaurant_ids: Sequence[str]) -> list[Restaurant]: ...

    def list_all(self) -> list[Restaurant]: ...


@runtime_checkable
class OrderRepository(Protocol):
    """Operational persistence port for online Order events (e.g., PostgreSQL)."""

    def create(self, order: Order) -> None: ...

    def list_by_user(self, user_id: str) -> list[Order]: ...

    def ingest_atomic(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
        idempotency_key: str,
    ) -> OrderIngestionResult | None: ...


@runtime_checkable
class FeatureStore(Protocol):
    """Low-latency online store for user features (e.g., Redis)."""

    def set_user_features(self, user: User) -> None: ...

    def get_user_features(self, user_id: str) -> User | None: ...

    def get_many_user_features(self, user_ids: Sequence[str]) -> dict[str, User]: ...

    def delete_user_features(self, user_id: str) -> bool: ...


@runtime_checkable
class VectorIndex(Protocol):
    """Nearest-neighbor vector search port (e.g., FAISS IndexFlatIP)."""

    def add(self, item_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None: ...

    def search(self, query_vector: Sequence[float], top_k: int) -> list[tuple[str, float]]: ...

    def save(self, path: Path) -> None: ...

    def load(self, path: Path) -> None: ...


@runtime_checkable
class UserQueryEncoder(Protocol):
    """Encodes a user + meal-time context into an L2-normalized query vector."""

    def encode_user_vector(
        self,
        user: User,
        hour_of_day: int,
        day_of_week: int,
    ) -> list[float]: ...


@runtime_checkable
class CandidateRanker(Protocol):
    """Stage-2 ranking port re-scoring filtered Stage-1 retrieval candidates."""

    def rank(
        self,
        user: User,
        candidates: Sequence[Recommendation],
        hour_of_day: int,
        day_of_week: int,
    ) -> list[Recommendation]: ...


@runtime_checkable
class OrderEventPublisher(Protocol):
    """Async event stream publisher port for decoupled order ingestion."""

    def publish_order_event(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
        idempotency_key: str,
    ) -> str: ...
