"""Application use case for recording online orders and refreshing user features.

Depends strictly on domain entities and Hexagonal Ports (no framework imports).
"""

from collections import Counter
from datetime import UTC, datetime
from uuid import uuid4

from food_recsys.domain.entities import Order, User
from food_recsys.domain.ports import (
    FeatureStore,
    OrderRepository,
    RestaurantRepository,
    UserRepository,
)


class RestaurantNotFoundError(ValueError):
    """Raised when an order references an unknown restaurant_id."""


class OrderService:
    """Persists online orders and synchronously refreshes PostgreSQL + Redis user features."""

    def __init__(
        self,
        order_repo: OrderRepository,
        user_repo: UserRepository,
        restaurant_repo: RestaurantRepository,
        feature_store: FeatureStore,
    ) -> None:
        self._order_repo = order_repo
        self._user_repo = user_repo
        self._restaurant_repo = restaurant_repo
        self._feature_store = feature_store

    def record_order(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
    ) -> tuple[Order, User]:
        """Record a new order, recompute user profile, and refresh Redis Feature Store."""
        restaurants = self._restaurant_repo.get_by_ids([restaurant_id])
        if not restaurants:
            raise RestaurantNotFoundError(f"Restaurant '{restaurant_id}' not found.")
        target_restaurant = restaurants[0]

        # Ensure user exists before inserting an order with FK to users.user_id
        existing_user = self._user_repo.get_by_id(user_id)
        if existing_user is None:
            seed_user = User(
                user_id=user_id,
                avg_ticket=round(order_value, 2),
                preferred_cuisine=target_restaurant.cuisine,
            )
            self._user_repo.upsert_many([seed_user])

        order = Order(
            order_id=f"ord_{uuid4().hex[:12]}",
            user_id=user_id,
            restaurant_id=restaurant_id,
            order_value=order_value,
            created_at=datetime.now(tz=UTC),
        )
        self._order_repo.create(order)

        # Recompute live user profile from recorded order history
        user_orders = self._order_repo.list_by_user(user_id)
        avg_ticket = round(
            sum(o.order_value for o in user_orders) / max(len(user_orders), 1),
            2,
        )
        ordered_rest_ids = list({o.restaurant_id for o in user_orders})
        ordered_rests = {
            r.restaurant_id: r for r in self._restaurant_repo.get_by_ids(ordered_rest_ids)
        }
        cuisine_counts = Counter(
            ordered_rests[o.restaurant_id].cuisine
            for o in user_orders
            if o.restaurant_id in ordered_rests
        )
        preferred_cuisine = (
            cuisine_counts.most_common(1)[0][0] if cuisine_counts else target_restaurant.cuisine
        )

        updated_user = User(
            user_id=user_id,
            avg_ticket=avg_ticket,
            preferred_cuisine=preferred_cuisine,
        )
        self._user_repo.upsert_many([updated_user])
        self._feature_store.set_user_features(updated_user)
        return order, updated_user
