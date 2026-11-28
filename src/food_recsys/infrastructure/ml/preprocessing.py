"""Temporal train/validation split and feature encoding for Two-Tower ML.

Key ML design choices:
- Temporal split prevents data leakage (never trains on future orders).
- Index 0 is reserved for unknown (<UNK>) IDs/cuisines to support cold-start.
- Hour of day and day of week use cyclical (sin/cos) encoding so 23:00 is
  geometrically close to 00:00.
"""

import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from food_recsys.domain.entities import Interaction, Restaurant, User

UNK_IDX = 0
NEUTRAL_ITEM_RATING = 4.0


def temporal_train_val_split(
    interactions: Sequence[Interaction],
    val_ratio: float = 0.2,
) -> tuple[list[Interaction], list[Interaction]]:
    """Split interactions chronologically so validation is strictly in the future."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be strictly between 0 and 1.")
    ordered = sorted(interactions, key=lambda item: item.timestamp)
    split_idx = int(len(ordered) * (1.0 - val_ratio))
    split_idx = max(1, min(split_idx, len(ordered) - 1))
    return ordered[:split_idx], ordered[split_idx:]


def temporal_three_way_split(
    interactions: Sequence[Interaction],
    ranker_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> tuple[list[Interaction], list[Interaction], list[Interaction]]:
    """Chronological 3-way split (Stage-1 Train -> Stage-2 Ranker Train -> Test).

    Prevents Stage-2 stacking leakage: the Stage-2 Ranker learns on out-of-fold
    Stage-1 scores from `stage2_train` (strictly after `stage1_train`), and all
    reported offline metrics are measured on the untouched `test` holdout.
    """
    if not (0.0 < ranker_ratio < 1.0 and 0.0 < test_ratio < 1.0):
        raise ValueError("ranker_ratio and test_ratio must be strictly between 0 and 1.")
    if ranker_ratio + test_ratio >= 1.0:
        raise ValueError("ranker_ratio + test_ratio must be strictly less than 1.0.")

    ordered = sorted(interactions, key=lambda item: item.timestamp)
    n = len(ordered)
    if n < 3:
        raise ValueError("At least 3 interactions are required for a 3-way split.")

    s1_end = max(1, int(n * (1.0 - ranker_ratio - test_ratio)))
    s2_end = max(s1_end + 1, int(n * (1.0 - test_ratio)))
    s2_end = min(s2_end, n - 1)
    return ordered[:s1_end], ordered[s1_end:s2_end], ordered[s2_end:]


def build_leak_free_profiles(
    users: Sequence[User],
    restaurants: Sequence[Restaurant],
    train_interactions: Sequence[Interaction],
) -> tuple[list[User], list[Restaurant]]:
    """Recompute user and item aggregate features strictly from `train_interactions`.

    Eliminates target/feature leakage from future validation/test interactions:
    - User `preferred_cuisine` and `avg_ticket` come only from training orders.
    - Unseen users fall back to `preferred_cuisine="unknown"` and global train mean ticket.
    - Restaurant `rating` is derived strictly from training-split repeat-order rate
      (unseen items receive a neutral 4.0 prior).
    """
    cuisine_by_rest = {r.restaurant_id: r.cuisine for r in restaurants}
    user_cuisines: dict[str, Counter[str]] = defaultdict(Counter)
    user_spend: dict[str, list[float]] = defaultdict(list)

    # Track per-item training reorder rate: fraction of training orders that are repeats
    seen_user_item: set[tuple[str, str]] = set()
    item_total: Counter[str] = Counter()
    item_reorders: Counter[str] = Counter()

    all_values: list[float] = []
    for inter in train_interactions:
        all_values.append(inter.order_value)
        user_spend[inter.user_id].append(inter.order_value)
        cuisine = cuisine_by_rest.get(inter.restaurant_id)
        if cuisine is not None:
            user_cuisines[inter.user_id][cuisine] += 1

        pair = (inter.user_id, inter.restaurant_id)
        item_total[inter.restaurant_id] += 1
        if pair in seen_user_item:
            item_reorders[inter.restaurant_id] += 1
        else:
            seen_user_item.add(pair)

    global_mean_ticket = round(sum(all_values) / max(len(all_values), 1), 2) if all_values else 50.0

    safe_users: list[User] = []
    for u in users:
        spends = user_spend.get(u.user_id)
        cuis_counts = user_cuisines.get(u.user_id)
        if spends:
            avg_ticket = round(sum(spends) / len(spends), 2)
            pref_cuisine = cuis_counts.most_common(1)[0][0] if cuis_counts else "unknown"
        else:
            avg_ticket = global_mean_ticket
            pref_cuisine = "unknown"
        safe_users.append(
            u.model_copy(
                update={
                    "avg_ticket": avg_ticket,
                    "preferred_cuisine": pref_cuisine,
                }
            )
        )

    safe_restaurants: list[Restaurant] = []
    for r in restaurants:
        total = item_total.get(r.restaurant_id, 0)
        if total > 0:
            reorder_rate = item_reorders.get(r.restaurant_id, 0) / total
            rating = round(min(5.0, max(1.0, 3.5 + 1.5 * reorder_rate)), 2)
        else:
            rating = NEUTRAL_ITEM_RATING
        safe_restaurants.append(r.model_copy(update={"rating": rating}))

    return safe_users, safe_restaurants


@dataclass(frozen=True)
class EncodedUserContext:
    """Numeric representation of a user + meal-time context for the User Tower."""

    user_idx: int
    cuisine_idx: int
    continuous: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class EncodedRestaurant:
    """Numeric representation of a restaurant for the Item Tower."""

    restaurant_idx: int
    cuisine_idx: int
    continuous: tuple[float, float, float]


class FeatureEncoder:
    """Fits vocabularies and scalers on training data and encodes entities to features."""

    def __init__(self) -> None:
        self.user_to_idx: dict[str, int] = {}
        self.restaurant_to_idx: dict[str, int] = {}
        self.cuisine_to_idx: dict[str, int] = {}
        self.ticket_mean: float = 50.0
        self.ticket_std: float = 25.0
        self.delivery_mean: float = 35.0
        self.delivery_std: float = 15.0
        self._is_fitted: bool = False

    @property
    def num_users(self) -> int:
        return len(self.user_to_idx) + 1

    @property
    def num_restaurants(self) -> int:
        return len(self.restaurant_to_idx) + 1

    @property
    def num_cuisines(self) -> int:
        return len(self.cuisine_to_idx) + 1

    def fit(self, users: Sequence[User], restaurants: Sequence[Restaurant]) -> "FeatureEncoder":
        """Learn ID vocabularies and z-score statistics from catalog/users."""
        self.user_to_idx = {u.user_id: idx + 1 for idx, u in enumerate(users)}
        self.restaurant_to_idx = {r.restaurant_id: idx + 1 for idx, r in enumerate(restaurants)}

        cuisines = sorted({r.cuisine for r in restaurants} | {u.preferred_cuisine for u in users})
        self.cuisine_to_idx = {c: idx + 1 for idx, c in enumerate(cuisines)}

        tickets = [u.avg_ticket for u in users]
        self.ticket_mean = sum(tickets) / max(len(tickets), 1)
        ticket_var = sum((t - self.ticket_mean) ** 2 for t in tickets) / max(len(tickets), 1)
        self.ticket_std = max(math.sqrt(ticket_var), 1e-6)

        deliveries = [float(r.avg_delivery_min) for r in restaurants]
        self.delivery_mean = sum(deliveries) / max(len(deliveries), 1)
        deliv_var = sum((d - self.delivery_mean) ** 2 for d in deliveries) / max(len(deliveries), 1)
        self.delivery_std = max(math.sqrt(deliv_var), 1e-6)

        self._is_fitted = True
        return self

    def encode_user_context(
        self,
        user: User,
        hour_of_day: int,
        day_of_week: int,
    ) -> EncodedUserContext:
        """Encode user profile + meal time into categorical indices and 5 floats."""
        self._ensure_fitted()
        hour_angle = 2.0 * math.pi * (hour_of_day / 24.0)
        day_angle = 2.0 * math.pi * (day_of_week / 7.0)
        norm_ticket = (user.avg_ticket - self.ticket_mean) / self.ticket_std

        return EncodedUserContext(
            user_idx=self.user_to_idx.get(user.user_id, UNK_IDX),
            cuisine_idx=self.cuisine_to_idx.get(user.preferred_cuisine, UNK_IDX),
            continuous=(
                math.sin(hour_angle),
                math.cos(hour_angle),
                math.sin(day_angle),
                math.cos(day_angle),
                norm_ticket,
            ),
        )

    def encode_restaurant(self, restaurant: Restaurant) -> EncodedRestaurant:
        """Encode restaurant attributes into categorical indices and 3 floats."""
        self._ensure_fitted()
        price_norm = (restaurant.price_tier - 1) / 3.0
        rating_norm = (restaurant.rating - 1.0) / 4.0
        delivery_norm = (restaurant.avg_delivery_min - self.delivery_mean) / self.delivery_std

        return EncodedRestaurant(
            restaurant_idx=self.restaurant_to_idx.get(restaurant.restaurant_id, UNK_IDX),
            cuisine_idx=self.cuisine_to_idx.get(restaurant.cuisine, UNK_IDX),
            continuous=(price_norm, rating_norm, delivery_norm),
        )

    def save(self, path: Path) -> None:
        """Persist fitted vocabularies and scaler statistics to JSON."""
        self._ensure_fitted()
        payload = {
            "user_to_idx": self.user_to_idx,
            "restaurant_to_idx": self.restaurant_to_idx,
            "cuisine_to_idx": self.cuisine_to_idx,
            "ticket_mean": self.ticket_mean,
            "ticket_std": self.ticket_std,
            "delivery_mean": self.delivery_mean,
            "delivery_std": self.delivery_std,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureEncoder":
        """Restore a previously persisted FeatureEncoder from JSON."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        encoder = cls()
        encoder.user_to_idx = dict(raw["user_to_idx"])
        encoder.restaurant_to_idx = dict(raw["restaurant_to_idx"])
        encoder.cuisine_to_idx = dict(raw["cuisine_to_idx"])
        encoder.ticket_mean = float(raw["ticket_mean"])
        encoder.ticket_std = float(raw["ticket_std"])
        encoder.delivery_mean = float(raw["delivery_mean"])
        encoder.delivery_std = float(raw["delivery_std"])
        encoder._is_fitted = True
        return encoder

    def _ensure_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("FeatureEncoder must be fitted before encoding.")
