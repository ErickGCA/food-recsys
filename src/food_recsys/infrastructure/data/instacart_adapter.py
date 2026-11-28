"""Instacart Market Basket dataset adapter implementing domain.ports.DatasetSource.

Maps official Instacart CSV files (orders.csv, products.csv, departments.csv,
order_products__prior.csv or order_products__train.csv) into canonical User,
Restaurant (item), and Interaction entities without modifying model, FAISS,
or FastAPI code.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from food_recsys.domain.entities import DatasetBundle, Interaction, Restaurant, User

_DEPARTMENT_PRICE_TIER: dict[str, int] = {
    "produce": 1,
    "bakery": 1,
    "canned goods": 1,
    "dry goods pasta": 1,
    "pantry": 2,
    "dairy eggs": 2,
    "beverages": 2,
    "snacks": 2,
    "frozen": 2,
    "breakfast": 2,
    "deli": 3,
    "international": 3,
    "meat seafood": 4,
    "alcohol": 4,
}


@dataclass(frozen=True)
class InstacartConfig:
    """Configuration for loading and bounding an Instacart CSV directory."""

    raw_dir: Path = Path("data/raw/instacart")
    max_users: int = 500
    max_items: int = 300
    max_interactions: int = 20_000
    export_parquet_dir: Path | None = None


class InstacartDatasetAdapter:
    """Adapts raw Instacart CSVs into the canonical DatasetBundle contract."""

    def __init__(self, config: InstacartConfig | None = None) -> None:
        self._config = config or InstacartConfig()

    def load(self) -> DatasetBundle:
        raw_dir = self._config.raw_dir
        orders_df = pd.read_csv(raw_dir / "orders.csv")
        products_df = pd.read_csv(raw_dir / "products.csv")
        departments_df = pd.read_csv(raw_dir / "departments.csv")

        order_products_path = raw_dir / "order_products__prior.csv"
        expected_eval_set = "prior"
        if not order_products_path.exists():
            order_products_path = raw_dir / "order_products__train.csv"
            expected_eval_set = "train"

        # Pick top-N most active users in the target eval_set BEFORE scanning order_products
        if "eval_set" in orders_df.columns:
            eligible_orders = orders_df[orders_df["eval_set"] == expected_eval_set]
        else:
            eligible_orders = orders_df
        top_users = eligible_orders["user_id"].value_counts().head(self._config.max_users).index
        orders_df = eligible_orders[eligible_orders["user_id"].isin(top_users)].copy()
        target_order_ids = set(orders_df["order_id"].unique())

        # Stream-filter large order_products CSVs in chunks to keep memory usage low
        chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(order_products_path, chunksize=500_000):
            filtered = chunk[chunk["order_id"].isin(target_order_ids)]
            if not filtered.empty:
                chunks.append(filtered)
        order_products_df = (
            pd.concat(chunks, ignore_index=True)
            if chunks
            else pd.DataFrame(columns=["order_id", "product_id", "reordered"])
        )

        merged = order_products_df.merge(
            orders_df[
                [
                    "order_id",
                    "user_id",
                    "order_number",
                    "order_dow",
                    "order_hour_of_day",
                    "days_since_prior_order",
                ]
            ],
            on="order_id",
            how="inner",
        )

        top_products = merged["product_id"].value_counts().head(self._config.max_items).index
        merged = merged[merged["product_id"].isin(top_products)].copy()

        products_full = products_df.merge(departments_df, on="department_id", how="left")
        products_full["department"] = (
            products_full["department"].fillna("other").astype(str).str.lower()
        )
        merged = merged.merge(
            products_full[["product_id", "product_name", "department"]],
            on="product_id",
            how="inner",
        )

        # Reconstruct chronological timestamps per user from cumulative days_since_prior_order
        user_orders = (
            orders_df[["order_id", "user_id", "order_number", "days_since_prior_order"]]
            .sort_values(["user_id", "order_number"])
            .copy()
        )
        user_orders["cum_days"] = (
            user_orders["days_since_prior_order"]
            .fillna(0.0)
            .groupby(user_orders["user_id"])
            .cumsum()
        )
        merged = merged.merge(user_orders[["order_id", "cum_days"]], on="order_id", how="left")

        if len(merged) > self._config.max_interactions:
            merged = merged.sort_values(["cum_days", "order_hour_of_day"]).tail(
                self._config.max_interactions
            )

        restaurants = self._build_restaurants(merged)
        users = self._build_users(merged)
        interactions = self._build_interactions(merged)

        bundle = DatasetBundle(
            users=users,
            restaurants=restaurants,
            interactions=interactions,
        )
        if self._config.export_parquet_dir is not None:
            self.export_parquet(bundle, self._config.export_parquet_dir)
        return bundle

    def _build_restaurants(self, merged: pd.DataFrame) -> list[Restaurant]:
        grouped = (
            merged[["product_id", "product_name", "department"]]
            .drop_duplicates(subset=["product_id"])
            .sort_values("product_id")
        )
        restaurants: list[Restaurant] = []
        for row in grouped.itertuples(index=False):
            dept = str(row.department)
            # Neutral 4.0 prior here; empirical reorder-based ratings are computed
            # strictly on the training split inside TwoTowerTrainer to prevent leakage.
            restaurants.append(
                Restaurant(
                    restaurant_id=f"ic_p_{int(row.product_id)}",
                    name=str(row.product_name),
                    cuisine=dept,
                    price_tier=_DEPARTMENT_PRICE_TIER.get(dept, 2),
                    rating=4.0,
                    avg_delivery_min=30,
                    open_hour=0,
                    close_hour=23,
                )
            )
        return restaurants

    def _build_users(self, merged: pd.DataFrame) -> list[User]:
        users: list[User] = []
        for user_id, group in merged.groupby("user_id"):
            preferred_dept = str(group["department"].mode().iloc[0])
            avg_items_per_order = len(group) / max(group["order_id"].nunique(), 1)
            avg_ticket = round(max(10.0, avg_items_per_order * 12.0), 2)
            users.append(
                User(
                    user_id=f"ic_u_{int(user_id)}",
                    avg_ticket=avg_ticket,
                    preferred_cuisine=preferred_dept,
                )
            )
        users.sort(key=lambda u: u.user_id)
        return users

    def _build_interactions(self, merged: pd.DataFrame) -> list[Interaction]:
        anchor = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        interactions: list[Interaction] = []
        for row in merged.itertuples(index=False):
            hour = int(row.order_hour_of_day) % 24
            dow = int(row.order_dow) % 7
            cum_days = float(row.cum_days) if pd.notna(row.cum_days) else 0.0
            ts = anchor + timedelta(days=cum_days, hours=hour)
            tier = _DEPARTMENT_PRICE_TIER.get(str(row.department), 2)
            interactions.append(
                Interaction(
                    user_id=f"ic_u_{int(row.user_id)}",
                    restaurant_id=f"ic_p_{int(row.product_id)}",
                    timestamp=ts,
                    hour_of_day=hour,
                    day_of_week=dow,
                    order_value=float(tier * 15.0),
                )
            )
        interactions.sort(key=lambda item: item.timestamp)
        return interactions

    @staticmethod
    def export_parquet(bundle: DatasetBundle, output_dir: Path) -> None:
        """Persist normalized canonical tables to Apache Parquet for offline ML."""
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([u.model_dump() for u in bundle.users]).to_parquet(
            output_dir / "users.parquet", index=False
        )
        pd.DataFrame([r.model_dump() for r in bundle.restaurants]).to_parquet(
            output_dir / "restaurants.parquet", index=False
        )
        pd.DataFrame([i.model_dump() for i in bundle.interactions]).to_parquet(
            output_dir / "interactions.parquet", index=False
        )
