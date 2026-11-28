"""Canonical domain entities for the food delivery recommendation system.

This module MUST remain framework-free (only Python stdlib and Pydantic).
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class User(BaseModel):
    """Represents a delivery platform customer."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    avg_ticket: float = Field(ge=0.0, description="Historical average order value.")
    preferred_cuisine: str = Field(
        min_length=1,
        description="Primary cuisine affinity, or 'unknown' for cold-start users.",
    )
    version: int = Field(
        default=1,
        ge=1,
        description="Monotonic profile version used for race-free Redis updates.",
    )


class Restaurant(BaseModel):
    """Represents a restaurant (candidate item) in the catalog."""

    model_config = ConfigDict(frozen=True)

    restaurant_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    cuisine: str = Field(min_length=1)
    price_tier: int = Field(ge=1, le=4, description="Price tier from 1 (budget) to 4 (premium).")
    rating: float = Field(ge=1.0, le=5.0, description="Average customer rating.")
    avg_delivery_min: int = Field(gt=0, description="Estimated delivery time in minutes.")
    open_hour: int = Field(default=0, ge=0, le=23, description="Opening hour (0..23).")
    close_hour: int = Field(default=23, ge=0, le=23, description="Closing hour (0..23).")

    def is_open_at(self, hour: int) -> bool:
        """Return True if the restaurant operates at the given hour (supports overnight spans)."""
        if self.open_hour <= self.close_hour:
            return self.open_hour <= hour <= self.close_hour
        # Overnight window, e.g., open 17:00 .. close 02:00
        return hour >= self.open_hour or hour <= self.close_hour


class Interaction(BaseModel):
    """Represents a historical food order event between a user and a restaurant."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    restaurant_id: str = Field(min_length=1)
    timestamp: datetime = Field(description="UTC timestamp of the order.")
    hour_of_day: int = Field(ge=0, le=23, description="Hour of the day (0..23) for meal context.")
    day_of_week: int = Field(ge=0, le=6, description="Day of week (Monday=0 .. Sunday=6).")
    order_value: float = Field(gt=0.0, description="Monetary value of the order.")


class Recommendation(BaseModel):
    """Represents a ranked restaurant recommendation returned to a user."""

    model_config = ConfigDict(frozen=True)

    restaurant: Restaurant
    score: float = Field(description="Cosine similarity / relevance score from retrieval.")


class Order(BaseModel):
    """Represents an online order recorded via the API write path."""

    model_config = ConfigDict(frozen=True)

    order_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    restaurant_id: str = Field(min_length=1)
    order_value: float = Field(gt=0.0, description="Monetary value of the order.")
    created_at: datetime = Field(description="UTC timestamp when the order was placed.")
    idempotency_key: str | None = Field(
        default=None,
        description="Client-supplied idempotency key preventing duplicate order ingestion.",
    )


class OrderIngestionResult(BaseModel):
    """Outcome of an atomic order ingestion (newly created or idempotent replay)."""

    model_config = ConfigDict(frozen=True)

    order: Order
    updated_user: User
    is_replay: bool = False


class DatasetBundle(BaseModel):
    """Canonical container emitted by any DatasetSource adapter (Mock or Real)."""

    model_config = ConfigDict(frozen=True)

    users: list[User]
    restaurants: list[Restaurant]
    interactions: list[Interaction]
