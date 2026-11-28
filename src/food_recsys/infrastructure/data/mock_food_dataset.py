"""Deterministic synthetic food delivery dataset generator.

Produces realistic delivery patterns so the Two-Tower neural network has
genuine learnable signal before plugging in real datasets (e.g., Instacart):
- Meal-time context: breakfast favors bakery/healthy, lunch favors
  brazilian/healthy, dinner favors pizza/burger/japanese.
- User affinity: users strongly prefer their favorite cuisine and a matching
  price tier, while still exploring other restaurants occasionally.
- Chronological order: interactions are sorted by UTC timestamp to support
  leakage-free temporal train/validation splits.
"""

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from food_recsys.domain.entities import DatasetBundle, Interaction, Restaurant, User

CUISINES: tuple[str, ...] = (
    "pizza",
    "burger",
    "japanese",
    "brazilian",
    "healthy",
    "bakery",
)

# Relative cuisine attractiveness by meal window
_MEAL_CUISINE_WEIGHTS: dict[str, dict[str, float]] = {
    "breakfast": {
        "bakery": 6.0,
        "healthy": 3.0,
        "brazilian": 0.5,
        "burger": 0.2,
        "pizza": 0.1,
        "japanese": 0.1,
    },
    "lunch": {
        "brazilian": 5.0,
        "healthy": 4.0,
        "japanese": 2.0,
        "burger": 1.5,
        "pizza": 1.0,
        "bakery": 1.0,
    },
    "dinner": {
        "pizza": 5.0,
        "burger": 4.5,
        "japanese": 4.0,
        "brazilian": 1.5,
        "healthy": 1.0,
        "bakery": 0.3,
    },
    "late_night": {
        "burger": 5.5,
        "pizza": 4.5,
        "japanese": 1.0,
        "brazilian": 0.5,
        "healthy": 0.3,
        "bakery": 0.5,
    },
}

_CUISINE_NAME_PREFIXES: dict[str, tuple[str, ...]] = {
    "pizza": ("Pizzaria", "Forneria", "Bella Massa"),
    "burger": ("Burger Lab", "Smash House", "Brava Grill"),
    "japanese": ("Sushi Zen", "Kuro Temaki", "Sakura Roll"),
    "brazilian": ("Sabor Caseiro", "Cantinho Mineiro", "Fogao Vivo"),
    "healthy": ("Verde Bowl", "Fit Kitchen", "Nutri Fresh"),
    "bakery": ("Padoca Central", "Cafe & Pao", "Croissant Club"),
}

_BASE_TICKET_BY_TIER: dict[int, float] = {
    1: 25.0,
    2: 45.0,
    3: 75.0,
    4: 120.0,
}

# Realistic operating hours (open_hour, close_hour); close < open means overnight
_OPERATING_HOURS_BY_CUISINE: dict[str, tuple[int, int]] = {
    "bakery": (6, 19),
    "healthy": (8, 21),
    "brazilian": (10, 22),
    "japanese": (11, 23),
    "pizza": (17, 2),
    "burger": (11, 3),
}


@dataclass(frozen=True)
class MockDatasetConfig:
    """Configuration for synthetic food delivery data generation."""

    num_users: int = 300
    num_restaurants: int = 120
    num_interactions: int = 6000
    span_days: int = 60
    seed: int = 42


def _meal_window(hour: int) -> str:
    if 6 <= hour <= 10:
        return "breakfast"
    if 11 <= hour <= 15:
        return "lunch"
    if 16 <= hour <= 22:
        return "dinner"
    return "late_night"


def _sample_order_hour(rng: random.Random) -> int:
    """Sample realistic delivery order hours including late-night (00:00..02:00)."""
    r = rng.random()
    if r < 0.14:
        return rng.randint(6, 10)  # breakfast
    if r < 0.46:
        return rng.randint(11, 14)  # lunch peak
    if r < 0.88:
        return rng.randint(18, 22)  # dinner peak
    return rng.choice([23, 0, 1, 2])  # late night


class MockFoodDataset:
    """DatasetSource adapter generating realistic synthetic delivery data."""

    def __init__(self, config: MockDatasetConfig | None = None) -> None:
        self._config = config or MockDatasetConfig()

    def load(self) -> DatasetBundle:
        rng = random.Random(self._config.seed)
        restaurants = self._generate_restaurants(rng)
        users = self._generate_users(rng)
        interactions = self._generate_interactions(rng, users, restaurants)
        return DatasetBundle(users=users, restaurants=restaurants, interactions=interactions)

    def _generate_restaurants(self, rng: random.Random) -> list[Restaurant]:
        restaurants: list[Restaurant] = []
        for idx in range(self._config.num_restaurants):
            cuisine = CUISINES[idx % len(CUISINES)]
            prefix = rng.choice(_CUISINE_NAME_PREFIXES[cuisine])
            price_tier = rng.randint(1, 4)
            rating = round(rng.uniform(3.6, 5.0), 2)
            avg_delivery_min = rng.randint(15, 60)
            open_hour, close_hour = _OPERATING_HOURS_BY_CUISINE[cuisine]
            restaurants.append(
                Restaurant(
                    restaurant_id=f"r_{idx:04d}",
                    name=f"{prefix} #{idx + 1}",
                    cuisine=cuisine,
                    price_tier=price_tier,
                    rating=rating,
                    avg_delivery_min=avg_delivery_min,
                    open_hour=open_hour,
                    close_hour=close_hour,
                )
            )
        return restaurants

    def _generate_users(self, rng: random.Random) -> list[User]:
        users: list[User] = []
        for idx in range(self._config.num_users):
            preferred_cuisine = rng.choice(CUISINES)
            preferred_tier = rng.randint(1, 4)
            base_ticket = _BASE_TICKET_BY_TIER[preferred_tier]
            avg_ticket = round(base_ticket * rng.uniform(0.85, 1.15), 2)
            users.append(
                User(
                    user_id=f"u_{idx:04d}",
                    avg_ticket=avg_ticket,
                    preferred_cuisine=preferred_cuisine,
                )
            )
        return users

    def _generate_interactions(
        self,
        rng: random.Random,
        users: list[User],
        restaurants: list[Restaurant],
    ) -> list[Interaction]:
        start_anchor = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
        interactions: list[Interaction] = []

        for _ in range(self._config.num_interactions):
            user = rng.choice(users)
            day_offset = rng.randint(0, self._config.span_days - 1)
            hour = _sample_order_hour(rng)
            minute = rng.randint(0, 59)
            ts = start_anchor + timedelta(days=day_offset, hours=hour, minutes=minute)

            window = _meal_window(hour)
            meal_weights = _MEAL_CUISINE_WEIGHTS[window]
            open_restaurants = [r for r in restaurants if r.is_open_at(hour)] or restaurants

            # Combine meal-time context, user cuisine affinity, price fit, and rating
            weights: list[float] = []
            for rest in open_restaurants:
                w = meal_weights[rest.cuisine]
                if rest.cuisine == user.preferred_cuisine:
                    w *= 3.5
                expected_ticket = _BASE_TICKET_BY_TIER[rest.price_tier]
                price_distance = abs(user.avg_ticket - expected_ticket) / 50.0
                w *= max(0.25, 1.5 - price_distance)
                w *= 0.5 + (rest.rating - 3.5) * 0.4
                weights.append(w)

            chosen = rng.choices(open_restaurants, weights=weights, k=1)[0]
            order_value = round(
                _BASE_TICKET_BY_TIER[chosen.price_tier] * rng.uniform(0.8, 1.3),
                2,
            )

            interactions.append(
                Interaction(
                    user_id=user.user_id,
                    restaurant_id=chosen.restaurant_id,
                    timestamp=ts,
                    hour_of_day=ts.hour,
                    day_of_week=ts.weekday(),
                    order_value=order_value,
                )
            )

        interactions.sort(key=lambda item: item.timestamp)
        return interactions
