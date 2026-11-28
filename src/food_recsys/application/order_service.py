"""Application use case for race-free, idempotent online order ingestion.

Depends strictly on domain entities and Hexagonal Ports (no framework imports).
"""

from collections.abc import Sequence

from food_recsys.domain.entities import OrderIngestionResult
from food_recsys.domain.ports import (
    FeatureStore,
    OrderRepository,
)


class RestaurantNotFoundError(ValueError):
    """Raised when an order references an unknown restaurant_id."""


class OrderService:
    """Ingests online orders atomically and refreshes Redis with monotonic versioning."""

    def __init__(
        self,
        order_repo: OrderRepository,
        feature_store: FeatureStore,
    ) -> None:
        self._order_repo = order_repo
        self._feature_store = feature_store

    def record_order(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
        idempotency_key: str,
    ) -> OrderIngestionResult:
        """Atomically persist an idempotent order and refresh the online Feature Store."""
        result = self._order_repo.ingest_atomic(
            user_id=user_id,
            restaurant_id=restaurant_id,
            order_value=order_value,
            idempotency_key=idempotency_key,
        )
        if result is None:
            raise RestaurantNotFoundError(f"Restaurant '{restaurant_id}' not found.")

        if not result.is_replay:
            # Monotonic version check + graceful degradation handled by FeatureStore adapter
            self._feature_store.set_user_features(result.updated_user)

        return result

    def record_orders_batch(
        self,
        items: Sequence[tuple[str, str, float, str]],
    ) -> list[OrderIngestionResult]:
        """Ingest a bounded batch of (user_id, restaurant_id, order_value, idempotency_key)."""
        results: list[OrderIngestionResult] = []
        for user_id, restaurant_id, order_value, idem_key in items:
            results.append(
                self.record_order(
                    user_id=user_id,
                    restaurant_id=restaurant_id,
                    order_value=order_value,
                    idempotency_key=idem_key,
                )
            )
        return results
