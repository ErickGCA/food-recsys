"""Offline training and artifact export entrypoint.

Run via:
    uv run python -m food_recsys.cli
    uv run python -m food_recsys.cli --seed-infra
    uv run python -m food_recsys.cli --dataset instacart --data-dir data/raw/instacart \
        --max-users 1500 --max-items 1000 --max-interactions 80000 --seeds 42,43,44
"""

import argparse
import statistics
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
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TrainingResult, TwoTowerTrainer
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


def _build_dataset_source(
    dataset: str,
    data_dir: Path | None,
    seed: int,
    max_users: int,
    max_items: int,
    max_interactions: int,
) -> DatasetSource:
    if dataset == "instacart":
        raw_dir = data_dir or Path("data/raw/instacart")
        return InstacartDatasetAdapter(
            InstacartConfig(
                raw_dir=raw_dir,
                max_users=max_users,
                max_items=max_items,
                max_interactions=max_interactions,
                export_parquet_dir=Path("data/processed/instacart"),
            )
        )
    return MockFoodDataset(MockDatasetConfig(seed=seed))


def _fmt_mean_std(values: list[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} +/- {statistics.stdev(values):.4f}"


def run_offline_pipeline(
    seed_infra: bool = False,
    dataset: str = "mock",
    data_dir: Path | None = None,
    max_users: int = 500,
    max_items: int = 300,
    max_interactions: int = 20_000,
    seeds: list[int] | None = None,
) -> Path:
    """Train Two-Tower on the chosen DatasetSource, export artifacts, and optionally seed infra."""
    settings = AppSettings()
    run_seeds = seeds or [settings.random_seed]
    source = _build_dataset_source(
        dataset=dataset,
        data_dir=data_dir,
        seed=run_seeds[0],
        max_users=max_users,
        max_items=max_items,
        max_interactions=max_interactions,
    )
    bundle = source.load()

    results: list[TrainingResult] = []
    for idx, seed in enumerate(run_seeds):
        train_cfg = TrainingConfig(
            seed=seed,
            capture_snapshots=(idx == 0),
        )
        results.append(TwoTowerTrainer(train_cfg).train(bundle))

    result = results[0]
    primary_cfg = TrainingConfig(seed=run_seeds[0])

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

    logq_report = run_logq_ab_comparison(bundle, primary_cfg, precomputed_with_logq=result)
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

    def _row(label: str, attr: str, suffix: str = "") -> str:
        recalls = _fmt_mean_std([getattr(r, attr).recall_at_k for r in results])
        ndcgs = _fmt_mean_std([getattr(r, attr).ndcg_at_k for r in results])
        return f"  {label:<22} | Recall@{k}={recalls} | NDCG@{k}={ndcgs}{suffix}"

    print(
        f"Training complete | dataset={dataset} | users={len(bundle.users)} "
        f"| items={len(bundle.restaurants)} | interactions={len(bundle.interactions)} "
        f"| seeds={run_seeds} | final_loss={result.loss_history[-1]:.4f}\n"
        + _row("Random Baseline", "random_baseline")
        + "\n"
        + _row("Popularity Baseline", "popularity_baseline")
        + "\n"
        + _row("Personal History", "personal_history_baseline")
        + "\n"
        + _row("Stage-1 Two-Tower", "val_metrics")
        + "\n"
        + _row("Stage-2 Ranked (OOF)", "ranked_val_metrics")
        + "\n"
        + _row(
            "Discovery (Filtered)",
            "discovery_val_metrics",
            f" (n={result.discovery_val_metrics.num_samples})",
        )
        + "\n"
        + _row("Cold-Start (ZeroHist)", "cold_start_val_metrics")
        + "\n"
        + f"  LogQ A/B Comparison    | WITH Recall@{k}={logq_report.with_logq.recall_at_k:.4f} "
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
    parser.add_argument("--max-users", type=int, default=500, help="Max users for Instacart slice.")
    parser.add_argument("--max-items", type=int, default=300, help="Max catalog items for slice.")
    parser.add_argument(
        "--max-interactions",
        type=int,
        default=20_000,
        help="Max chronological interactions for Instacart slice.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42",
        help="Comma-separated random seeds for multi-seed evaluation (e.g., 42,43,44).",
    )
    parser.add_argument(
        "--seed-infra",
        action="store_true",
        help="Also populate PostgreSQL catalog/users and warm Redis Feature Store.",
    )
    args = parser.parse_args()
    parsed_seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    run_offline_pipeline(
        seed_infra=bool(args.seed_infra),
        dataset=str(args.dataset),
        data_dir=args.data_dir,
        max_users=int(args.max_users),
        max_items=int(args.max_items),
        max_interactions=int(args.max_interactions),
        seeds=parsed_seeds,
    )
