"""Unit tests for canonical domain entities and data contract invariants."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from food_recsys.domain.entities import Interaction, Recommendation, Restaurant, User


class TestUserEntity:
    def test_creates_valid_frozen_user(self) -> None:
        # Given valid user fields
        user = User(user_id="u_001", avg_ticket=45.5, preferred_cuisine="japanese")

        # Then fields are stored and entity is immutable
        assert user.user_id == "u_001"
        assert user.avg_ticket == 45.5
        assert user.preferred_cuisine == "japanese"
        with pytest.raises(ValidationError):
            user.avg_ticket = 99.0  # type: ignore[misc]

    def test_rejects_negative_avg_ticket(self) -> None:
        with pytest.raises(ValidationError):
            User(user_id="u_001", avg_ticket=-1.0, preferred_cuisine="pizza")


class TestRestaurantEntity:
    def test_creates_valid_restaurant(self) -> None:
        restaurant = Restaurant(
            restaurant_id="r_001",
            name="Sushi House",
            cuisine="japanese",
            price_tier=3,
            rating=4.8,
            avg_delivery_min=35,
        )
        assert restaurant.restaurant_id == "r_001"
        assert restaurant.price_tier == 3

    def test_is_open_at_handles_daytime_and_overnight_windows(self) -> None:
        bakery = Restaurant(
            restaurant_id="r_bakery",
            name="Padoca",
            cuisine="bakery",
            price_tier=1,
            rating=4.5,
            avg_delivery_min=20,
            open_hour=6,
            close_hour=19,
        )
        assert bakery.is_open_at(8) is True
        assert bakery.is_open_at(1) is False

        pizzeria = Restaurant(
            restaurant_id="r_pizza",
            name="Forneria",
            cuisine="pizza",
            price_tier=2,
            rating=4.7,
            avg_delivery_min=30,
            open_hour=17,
            close_hour=2,
        )
        assert pizzeria.is_open_at(22) is True
        assert pizzeria.is_open_at(1) is True
        assert pizzeria.is_open_at(8) is False

    @pytest.mark.parametrize("invalid_tier", [0, 5])
    def test_rejects_out_of_range_price_tier(self, invalid_tier: int) -> None:
        with pytest.raises(ValidationError):
            Restaurant(
                restaurant_id="r_001",
                name="Test",
                cuisine="pizza",
                price_tier=invalid_tier,
                rating=4.5,
                avg_delivery_min=30,
            )

    @pytest.mark.parametrize("invalid_rating", [0.5, 5.1])
    def test_rejects_out_of_range_rating(self, invalid_rating: float) -> None:
        with pytest.raises(ValidationError):
            Restaurant(
                restaurant_id="r_001",
                name="Test",
                cuisine="pizza",
                price_tier=2,
                rating=invalid_rating,
                avg_delivery_min=30,
            )


class TestInteractionEntity:
    def test_creates_valid_interaction(self) -> None:
        ts = datetime(2026, 11, 20, 20, 30, tzinfo=UTC)
        interaction = Interaction(
            user_id="u_001",
            restaurant_id="r_001",
            timestamp=ts,
            hour_of_day=20,
            day_of_week=4,
            order_value=62.0,
        )
        assert interaction.hour_of_day == 20
        assert interaction.day_of_week == 4

    @pytest.mark.parametrize("invalid_hour", [-1, 24])
    def test_rejects_invalid_hour_of_day(self, invalid_hour: int) -> None:
        with pytest.raises(ValidationError):
            Interaction(
                user_id="u_001",
                restaurant_id="r_001",
                timestamp=datetime(2026, 11, 20, 12, 0, tzinfo=UTC),
                hour_of_day=invalid_hour,
                day_of_week=4,
                order_value=40.0,
            )

    def test_rejects_non_positive_order_value(self) -> None:
        with pytest.raises(ValidationError):
            Interaction(
                user_id="u_001",
                restaurant_id="r_001",
                timestamp=datetime(2026, 11, 20, 12, 0, tzinfo=UTC),
                hour_of_day=12,
                day_of_week=4,
                order_value=0.0,
            )


class TestRecommendationEntity:
    def test_creates_recommendation_with_score(self) -> None:
        restaurant = Restaurant(
            restaurant_id="r_001",
            name="Pizzaria Bella",
            cuisine="pizza",
            price_tier=2,
            rating=4.6,
            avg_delivery_min=28,
        )
        rec = Recommendation(restaurant=restaurant, score=0.92)
        assert rec.score == pytest.approx(0.92)
        assert rec.restaurant.cuisine == "pizza"
