"""Unit & ML tests for Training Time Machine epoch snapshots and LogQ A/B comparison."""

from pathlib import Path

from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)
from food_recsys.infrastructure.ml.inspection_artifacts import (
    load_epoch_snapshots,
    load_logq_comparison,
    run_logq_ab_comparison,
    save_epoch_snapshots,
    save_logq_comparison,
)
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TwoTowerTrainer


class TestTrainingTimeMachineAndLogQ:
    def test_trainer_captures_ordered_epoch_snapshots_and_persists_json(
        self, tmp_path: Path
    ) -> None:
        bundle = MockFoodDataset(
            MockDatasetConfig(num_users=25, num_restaurants=18, num_interactions=240, seed=42)
        ).load()
        cfg = TrainingConfig(
            epochs=4,
            batch_size=64,
            embedding_dim=16,
            hidden_dim=32,
            snapshot_epochs=(0, 1, 2, 4),
            seed=42,
        )
        result = TwoTowerTrainer(cfg).train(bundle)

        assert [s.epoch for s in result.epoch_snapshots] == [0, 1, 2, 4]
        for snap in result.epoch_snapshots:
            assert len(snap.points) == len(bundle.restaurants)
            assert 0.0 <= snap.recall_at_k <= 1.0
            assert 0.0 <= snap.ndcg_at_k <= 1.0

        # Final epoch should improve loss over epoch 1
        assert result.epoch_snapshots[-1].train_loss < result.epoch_snapshots[1].train_loss

        out_path = tmp_path / "training_snapshots.json"
        save_epoch_snapshots(result.epoch_snapshots, out_path)
        reloaded = load_epoch_snapshots(out_path)
        assert len(reloaded) == 4
        assert reloaded[-1].epoch == 4
        assert len(reloaded[-1].points) == len(bundle.restaurants)

    def test_logq_ab_comparison_computes_metrics_coverage_and_persists_json(
        self, tmp_path: Path
    ) -> None:
        bundle = MockFoodDataset(
            MockDatasetConfig(num_users=25, num_restaurants=18, num_interactions=240, seed=42)
        ).load()
        cfg = TrainingConfig(
            epochs=3,
            batch_size=64,
            embedding_dim=16,
            hidden_dim=32,
            eval_k=5,
            seed=42,
        )
        report = run_logq_ab_comparison(bundle, cfg)

        assert report.k == 5
        assert report.with_logq.use_logq is True
        assert report.without_logq.use_logq is False
        assert 0.0 <= report.with_logq.catalog_coverage <= 1.0
        assert 0.0 <= report.without_logq.catalog_coverage <= 1.0
        assert len(report.with_logq.top_items) > 0
        assert len(report.without_logq.top_items) > 0

        out_path = tmp_path / "logq_comparison.json"
        save_logq_comparison(report, out_path)
        reloaded = load_logq_comparison(out_path)
        assert reloaded.k == 5
        assert reloaded.with_logq.recall_at_k == report.with_logq.recall_at_k
