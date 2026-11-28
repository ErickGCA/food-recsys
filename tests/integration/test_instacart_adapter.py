"""Contract and plug-and-play integration tests for InstacartDatasetAdapter."""

from pathlib import Path

import pandas as pd

from food_recsys.domain.ports import DatasetSource
from food_recsys.infrastructure.data.instacart_adapter import (
    InstacartConfig,
    InstacartDatasetAdapter,
)
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TwoTowerTrainer


def _write_sample_instacart_csvs(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {"department_id": 1, "department": "bakery"},
            {"department_id": 2, "department": "produce"},
            {"department_id": 3, "department": "snacks"},
        ]
    ).to_csv(raw_dir / "departments.csv", index=False)

    pd.DataFrame(
        [
            {
                "product_id": 10,
                "product_name": "Sourdough Bread",
                "aisle_id": 1,
                "department_id": 1,
            },
            {"product_id": 11, "product_name": "Croissant", "aisle_id": 1, "department_id": 1},
            {"product_id": 20, "product_name": "Organic Banana", "aisle_id": 2, "department_id": 2},
            {"product_id": 21, "product_name": "Baby Spinach", "aisle_id": 2, "department_id": 2},
            {"product_id": 30, "product_name": "Sea Salt Chips", "aisle_id": 3, "department_id": 3},
        ]
    ).to_csv(raw_dir / "products.csv", index=False)

    orders = []
    order_products = []
    order_id = 100
    for user_id in range(1, 11):
        for order_num in range(1, 6):
            order_id += 1
            hour = 8 if user_id <= 5 else 20
            orders.append(
                {
                    "order_id": order_id,
                    "user_id": user_id,
                    "eval_set": "prior",
                    "order_number": order_num,
                    "order_dow": order_num % 7,
                    "order_hour_of_day": hour,
                    "days_since_prior_order": None if order_num == 1 else 7.0,
                }
            )
            pids = [10, 11, 20] if user_id <= 5 else [21, 30]
            for pos, pid in enumerate(pids, start=1):
                order_products.append(
                    {
                        "order_id": order_id,
                        "product_id": pid,
                        "add_to_cart_order": pos,
                        "reordered": 0 if order_num == 1 else 1,
                    }
                )

    pd.DataFrame(orders).to_csv(raw_dir / "orders.csv", index=False)
    pd.DataFrame(order_products).to_csv(raw_dir / "order_products__prior.csv", index=False)


class TestInstacartDatasetAdapter:
    def test_conforms_to_protocol_exports_parquet_and_trains_two_tower(
        self, tmp_path: Path
    ) -> None:
        raw_dir = tmp_path / "raw_instacart"
        parquet_dir = tmp_path / "processed_instacart"
        _write_sample_instacart_csvs(raw_dir)

        adapter = InstacartDatasetAdapter(
            InstacartConfig(
                raw_dir=raw_dir,
                max_users=50,
                max_items=50,
                export_parquet_dir=parquet_dir,
            )
        )
        assert isinstance(adapter, DatasetSource)

        bundle = adapter.load()
        assert len(bundle.users) == 10
        assert len(bundle.restaurants) == 5
        assert len(bundle.interactions) == 125

        # Chronological ordering for leakage-free temporal split
        timestamps = [i.timestamp for i in bundle.interactions]
        assert timestamps == sorted(timestamps)

        # Parquet export check
        assert (parquet_dir / "users.parquet").exists()
        assert (parquet_dir / "restaurants.parquet").exists()
        assert (parquet_dir / "interactions.parquet").exists()

        # Plug-and-play compatibility: TwoTowerTrainer works without any model changes
        result = TwoTowerTrainer(
            TrainingConfig(epochs=3, batch_size=32, embedding_dim=16, hidden_dim=32, seed=42)
        ).train(bundle)
        assert len(result.loss_history) == 3
        assert result.val_metrics.num_samples > 0
