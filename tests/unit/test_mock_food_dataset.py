"""Unit tests for the deterministic MockFoodDataset adapter."""

from collections import Counter

from food_recsys.domain.ports import DatasetSource
from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)


class TestMockFoodDataset:
    def test_conforms_to_dataset_source_protocol(self) -> None:
        adapter = MockFoodDataset(
            MockDatasetConfig(num_users=10, num_restaurants=12, num_interactions=50)
        )
        assert isinstance(adapter, DatasetSource)

    def test_is_deterministic_for_same_seed(self) -> None:
        # Given two generators with the exact same seed
        cfg = MockDatasetConfig(num_users=20, num_restaurants=15, num_interactions=100, seed=42)
        bundle_a = MockFoodDataset(cfg).load()
        bundle_b = MockFoodDataset(cfg).load()

        # Then outputs are identical
        assert bundle_a.users == bundle_b.users
        assert bundle_a.restaurants == bundle_b.restaurants
        assert bundle_a.interactions == bundle_b.interactions

    def test_generates_valid_referential_integrity_and_sorted_timestamps(self) -> None:
        cfg = MockDatasetConfig(num_users=30, num_restaurants=20, num_interactions=200, seed=7)
        bundle = MockFoodDataset(cfg).load()

        user_ids = {u.user_id for u in bundle.users}
        restaurants_by_id = {r.restaurant_id: r for r in bundle.restaurants}

        assert len(bundle.users) == 30
        assert len(bundle.restaurants) == 20
        assert len(bundle.interactions) == 200

        timestamps = [i.timestamp for i in bundle.interactions]
        assert timestamps == sorted(timestamps)

        for interaction in bundle.interactions:
            assert interaction.user_id in user_ids
            assert interaction.restaurant_id in restaurants_by_id
            assert interaction.hour_of_day == interaction.timestamp.hour
            assert interaction.day_of_week == interaction.timestamp.weekday()
            assert restaurants_by_id[interaction.restaurant_id].is_open_at(interaction.hour_of_day)

    def test_encodes_realistic_meal_time_signal(self) -> None:
        # Given a larger synthetic sample
        cfg = MockDatasetConfig(num_users=100, num_restaurants=60, num_interactions=2000, seed=42)
        bundle = MockFoodDataset(cfg).load()
        cuisine_by_id = {r.restaurant_id: r.cuisine for r in bundle.restaurants}

        # When comparing breakfast (6..10) vs dinner (18..22) cuisine counts
        breakfast_cuisines = Counter(
            cuisine_by_id[i.restaurant_id] for i in bundle.interactions if 6 <= i.hour_of_day <= 10
        )
        dinner_cuisines = Counter(
            cuisine_by_id[i.restaurant_id] for i in bundle.interactions if 18 <= i.hour_of_day <= 22
        )

        # Then bakery dominates breakfast more than pizza, and pizza/burger/japanese dominate dinner
        assert breakfast_cuisines["bakery"] > breakfast_cuisines["pizza"]
        assert (
            dinner_cuisines["pizza"] + dinner_cuisines["burger"] + dinner_cuisines["japanese"]
        ) > dinner_cuisines["bakery"]
