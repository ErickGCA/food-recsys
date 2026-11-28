"""Unit tests for temporal split, feature encoding, and offline retrieval metrics."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from food_recsys.domain.entities import Interaction, Restaurant, User
from food_recsys.infrastructure.ml.metrics import ndcg_at_k, recall_at_k
from food_recsys.infrastructure.ml.preprocessing import (
    UNK_IDX,
    FeatureEncoder,
    temporal_train_val_split,
)


class TestTemporalSplit:
    def test_splits_strictly_chronologically_without_leakage(self) -> None:
        interactions = [
            Interaction(
                user_id="u_1",
                restaurant_id="r_1",
                timestamp=datetime(2026, 10, day, 19, 0, tzinfo=UTC),
                hour_of_day=19,
                day_of_week=0,
                order_value=45.0,
            )
            for day in [5, 1, 4, 2, 3]
        ]
        train, val = temporal_train_val_split(interactions, val_ratio=0.2)

        assert len(train) == 4
        assert len(val) == 1
        assert max(i.timestamp for i in train) < min(i.timestamp for i in val)


class TestFeatureEncoder:
    def test_handles_cold_start_and_roundtrips_json(self, tmp_path: Path) -> None:
        users = [
            User(user_id="u_1", avg_ticket=40.0, preferred_cuisine="pizza"),
            User(user_id="u_2", avg_ticket=80.0, preferred_cuisine="japanese"),
        ]
        restaurants = [
            Restaurant(
                restaurant_id="r_1",
                name="Pizzaria",
                cuisine="pizza",
                price_tier=2,
                rating=4.5,
                avg_delivery_min=30,
            ),
            Restaurant(
                restaurant_id="r_2",
                name="Sushi",
                cuisine="japanese",
                price_tier=4,
                rating=4.9,
                avg_delivery_min=45,
            ),
        ]

        encoder = FeatureEncoder().fit(users, restaurants)
        save_path = tmp_path / "encoder.json"
        encoder.save(save_path)
        loaded = FeatureEncoder.load(save_path)

        # Known user gets non-zero index
        known = loaded.encode_user_context(users[0], hour_of_day=20, day_of_week=4)
        assert known.user_idx > UNK_IDX
        assert len(known.continuous) == 5

        # Unseen cold-start user maps safely to UNK_IDX (0)
        cold_user = User(user_id="u_new", avg_ticket=55.0, preferred_cuisine="unknown")
        cold = loaded.encode_user_context(cold_user, hour_of_day=12, day_of_week=2)
        assert cold.user_idx == UNK_IDX
        assert cold.cuisine_idx == UNK_IDX


class TestMetrics:
    def test_recall_and_ndcg_reward_top_ranks(self) -> None:
        recs = ["r_1", "r_2", "r_3", "r_4"]
        assert recall_at_k(recs, "r_2", k=3) == 1.0
        assert recall_at_k(recs, "r_4", k=3) == 0.0
        assert ndcg_at_k(recs, "r_1", k=3) == pytest.approx(1.0)
        assert ndcg_at_k(recs, "r_2", k=3) < ndcg_at_k(recs, "r_1", k=3)
        assert ndcg_at_k(recs, "r_999", k=3) == 0.0
