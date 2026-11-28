"""Tests verifying anti-leakage guarantees, 3-way temporal split, and sliced metrics."""

from datetime import UTC, datetime, timedelta

from food_recsys.domain.entities import Interaction, Restaurant, User
from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)
from food_recsys.infrastructure.ml.preprocessing import (
    build_leak_free_profiles,
    temporal_three_way_split,
)
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TwoTowerTrainer


class TestThreeWaySplitAndLeakFreeProfiles:
    def test_three_way_split_is_strictly_chronological_and_disjoint(self) -> None:
        base = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
        interactions = [
            Interaction(
                user_id="u_1",
                restaurant_id="r_1",
                timestamp=base + timedelta(hours=i),
                hour_of_day=(12 + i) % 24,
                day_of_week=0,
                order_value=40.0,
            )
            for i in range(100)
        ]
        s1, s2, test = temporal_three_way_split(interactions, ranker_ratio=0.2, test_ratio=0.2)

        assert len(s1) == 60
        assert len(s2) == 20
        assert len(test) == 20
        assert max(i.timestamp for i in s1) < min(i.timestamp for i in s2)
        assert max(i.timestamp for i in s2) < min(i.timestamp for i in test)

    def test_build_leak_free_profiles_ignores_future_interactions(self) -> None:
        users = [
            User(user_id="u_1", avg_ticket=999.0, preferred_cuisine="future_leak"),
            User(user_id="u_unseen", avg_ticket=888.0, preferred_cuisine="future_leak"),
        ]
        restaurants = [
            Restaurant(
                restaurant_id="r_1",
                name="Pizza Place",
                cuisine="pizza",
                price_tier=2,
                rating=5.0,
                avg_delivery_min=30,
            ),
            Restaurant(
                restaurant_id="r_unseen",
                name="Unseen Place",
                cuisine="sushi",
                price_tier=3,
                rating=5.0,
                avg_delivery_min=30,
            ),
        ]
        ts = datetime(2026, 1, 1, 20, 0, tzinfo=UTC)
        train_only = [
            Interaction(
                user_id="u_1",
                restaurant_id="r_1",
                timestamp=ts,
                hour_of_day=20,
                day_of_week=4,
                order_value=50.0,
            ),
            Interaction(
                user_id="u_1",
                restaurant_id="r_1",
                timestamp=ts + timedelta(days=1),
                hour_of_day=20,
                day_of_week=5,
                order_value=70.0,
            ),
        ]

        safe_users, safe_rests = build_leak_free_profiles(users, restaurants, train_only)
        by_uid = {u.user_id: u for u in safe_users}
        by_rid = {r.restaurant_id: r for r in safe_rests}

        # u_1 profile must come strictly from train_only (pizza, avg 60.0)
        assert by_uid["u_1"].preferred_cuisine == "pizza"
        assert by_uid["u_1"].avg_ticket == 60.0

        # u_unseen had 0 training interactions -> must NOT keep future_leak values
        assert by_uid["u_unseen"].preferred_cuisine == "unknown"
        assert by_uid["u_unseen"].avg_ticket == 60.0

        # r_unseen had 0 training interactions -> neutral prior rating (4.0)
        assert by_rid["r_unseen"].rating == 4.0
        # r_1 was reordered by u_1 -> rating strictly derived from train_only reorder rate
        assert by_rid["r_1"].rating > 4.0


class TestTrainerRigorMetrics:
    def test_trainer_reports_discovery_and_cold_start_metrics_with_user_id_dropout(self) -> None:
        bundle = MockFoodDataset(
            MockDatasetConfig(num_users=40, num_restaurants=25, num_interactions=600, seed=42)
        ).load()
        cfg = TrainingConfig(
            epochs=4,
            batch_size=64,
            embedding_dim=16,
            hidden_dim=32,
            user_id_dropout=0.2,
            capture_snapshots=False,
            seed=42,
        )
        result = TwoTowerTrainer(cfg).train(bundle)

        assert 0.0 <= result.discovery_val_metrics.recall_at_k <= 1.0
        assert 0.0 <= result.cold_start_val_metrics.recall_at_k <= 1.0
        assert 0.0 <= result.personal_history_baseline.recall_at_k <= 1.0
        assert result.cold_start_val_metrics.num_samples > 0
        assert result.personal_history_baseline.num_samples > 0

    def test_unseen_test_users_map_to_unk_idx_in_encoder(self) -> None:
        bundle = MockFoodDataset(
            MockDatasetConfig(num_users=30, num_restaurants=15, num_interactions=200, seed=42)
        ).load()
        # Add an extra user with zero interactions in the dataset
        extra_user = User(user_id="u_never_in_train", avg_ticket=90.0, preferred_cuisine="pizza")
        bundle_with_extra = bundle.model_copy(update={"users": [*bundle.users, extra_user]})

        cfg = TrainingConfig(
            epochs=2,
            batch_size=32,
            embedding_dim=16,
            hidden_dim=16,
            capture_snapshots=False,
            seed=42,
        )
        result = TwoTowerTrainer(cfg).train(bundle_with_extra)
        assert "u_never_in_train" not in result.encoder.user_to_idx
