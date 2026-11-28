"""Offline training and artifact export entrypoint.

Run via:
    uv run python -m food_recsys.cli
    uv run python -m food_recsys.cli --seed-infra
    uv run python -m food_recsys.cli --dataset instacart --data-dir data/raw/instacart --seed-infra
"""

import argparse
from pathlib import Path

import torch

from food_recsys.domain.ports import DatasetSource
from food_recsys.infrastructure.config import AppSettings
from food_recsys.infrastructure.data.instacart_adapter import (
    InstacartConfig,
    InstacartDatasetAdapter,
)
from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)
from food_recsys.infrastructure.ml.inspection_artifacts import (
    run_logq_ab_comparison,
    save_epoch_snapshots,
    save_logq_comparison,
)
from food_recsys.infrastructure.ml.query_encoder import PyTorchUserQueryEncoder
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TwoTowerTrainer
from food_recsys.infrastructure.storage.postgres_models import (
    create_db_engine,
    init_schema,
)
from food_recsys.infrastructure.storage.postgres_repositories import (
    PostgresRestaurantRepository,
    PostgresUserRepository,
)
from food_recsys.infrastructure.storage.redis_feature_store import RedisFeatureStore
from food_recsys.infrastructure.vector_db.faiss_index import FaissVectorIndex


def _build_dataset_source(dataset: str, data_dir: Path | None, seed: int) -> DatasetSource:
    if dataset == "instacart":
        raw_dir = data_dir or Path("data/raw/instacart")
        return InstacartDatasetAdapter(
            InstacartConfig(
                raw_dir=raw_dir,
                export_parquet_dir=Path("data/processed/instacart"),
            )
        )
    return MockFoodDataset(MockDatasetConfig(seed=seed))


def run_offline_pipeline(
    seed_infra: bool = False,
    dataset: str = "mock",
    data_dir: Path | None = None,
) -> Path:
    """Train Two-Tower on the chosen DatasetSource, export artifacts, and optionally seed infra."""
    settings = AppSettings()
    source = _build_dataset_source(dataset=dataset, data_dir=data_dir, seed=settings.random_seed)
    bundle = source.load()
    train_cfg = TrainingConfig(seed=settings.random_seed)
    result = TwoTowerTrainer(train_cfg).train(bundle)

    artifacts_dir = settings.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "config": result.model.config,
            "state_dict": result.model.state_dict(),
        },
        artifacts_dir / "two_tower.pt",
    )
    result.encoder.save(artifacts_dir / "encoder.json")
    result.ranker.save(artifacts_dir / "ranker.pt")
    save_epoch_snapshots(result.epoch_snapshots, artifacts_dir / "training_snapshots.json")

    logq_report = run_logq_ab_comparison(bundle, train_cfg, precomputed_with_logq=result)
    save_logq_comparison(logq_report, artifacts_dir / "logq_comparison.json")

    query_encoder = PyTorchUserQueryEncoder(result.model, result.encoder)
    item_ids, item_vectors = query_encoder.encode_catalog(bundle.restaurants)
    faiss_index = FaissVectorIndex(dimension=result.model.config.embedding_dim)
    faiss_index.add(item_ids, item_vectors)
    faiss_index.save(artifacts_dir / "catalog.faiss")

    if seed_infra:
        engine = create_db_engine(settings.database_url)
        init_schema(engine)
        PostgresUserRepository(engine).upsert_many(bundle.users)
        PostgresRestaurantRepository(engine).upsert_many(bundle.restaurants)
        feature_store = RedisFeatureStore.from_url(
            settings.redis_url, ttl_seconds=settings.feature_ttl_seconds
        )
        for user in bundle.users:
            feature_store.set_user_features(user)

    k = result.val_metrics.k
    print(
        f"Training complete | final_loss={result.loss_history[-1]:.4f}\n"
        f"  Random Baseline      | Recall@{k}={result.random_baseline.recall_at_k:.4f} "
        f"| NDCG@{k}={result.random_baseline.ndcg_at_k:.4f}\n"
        f"  Popularity Baseline  | Recall@{k}={result.popularity_baseline.recall_at_k:.4f} "
        f"| NDCG@{k}={result.popularity_baseline.ndcg_at_k:.4f}\n"
        f"  Stage-1 Two-Tower    | Recall@{k}={result.val_metrics.recall_at_k:.4f} "
        f"| NDCG@{k}={result.val_metrics.ndcg_at_k:.4f}\n"
        f"  Stage-2 Ranked (MLP) | Recall@{k}={result.ranked_val_metrics.recall_at_k:.4f} "
        f"| NDCG@{k}={result.ranked_val_metrics.ndcg_at_k:.4f}\n"
        f"  LogQ A/B Comparison  | WITH Recall@{k}={logq_report.with_logq.recall_at_k:.4f} "
        f"(cov={logq_report.with_logq.catalog_coverage:.2%}) vs "
        f"WITHOUT Recall@{k}={logq_report.without_logq.recall_at_k:.4f} "
        f"(cov={logq_report.without_logq.catalog_coverage:.2%})"
    )
    return artifacts_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Two-Tower model and export artifacts.")
    parser.add_argument(
        "--dataset",
        choices=["mock", "instacart"],
        default="mock",
        help="Dataset source adapter to train on (default: mock).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to raw CSV directory when using --dataset instacart.",
    )
    parser.add_argument(
        "--seed-infra",
        action="store_true",
        help="Also populate PostgreSQL catalog/users and warm Redis Feature Store.",
    )
    args = parser.parse_args()
    run_offline_pipeline(
        seed_infra=bool(args.seed_infra),
        dataset=str(args.dataset),
        data_dir=args.data_dir,
    )
