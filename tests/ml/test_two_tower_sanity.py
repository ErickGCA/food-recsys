"""Mandatory ML sanity checks for the Two-Tower neural network.

Verifies:
1. Exact output tensor shapes (B, D).
2. Unit L2 normalization (||v||_2 ~= 1.0) on both towers for FAISS cosine search.
3. Loss strictly decreases during training (gradients flow properly).
4. Trained model outperforms random baseline in Recall@10 and NDCG@10.
"""

import torch

from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)
from food_recsys.infrastructure.ml.trainer import (
    TrainingConfig,
    TwoTowerTrainer,
    seed_everything,
)
from food_recsys.infrastructure.ml.two_tower import TwoTowerConfig, TwoTowerModel


class TestTwoTowerSanity:
    def test_output_shapes_and_unit_l2_norm(self) -> None:
        seed_everything(42)
        cfg = TwoTowerConfig(
            num_users=20,
            num_restaurants=15,
            num_cuisines=7,
            embedding_dim=64,
        )
        model = TwoTowerModel(cfg)
        batch_size = 8

        u_vecs = model.encode_user(
            user_idx=torch.randint(0, 20, (batch_size,)),
            cuisine_idx=torch.randint(0, 7, (batch_size,)),
            continuous=torch.randn(batch_size, 5),
        )
        i_vecs = model.encode_item(
            restaurant_idx=torch.randint(0, 15, (batch_size,)),
            cuisine_idx=torch.randint(0, 7, (batch_size,)),
            continuous=torch.randn(batch_size, 3),
        )

        assert u_vecs.shape == (batch_size, 64)
        assert i_vecs.shape == (batch_size, 64)

        u_norms = torch.linalg.vector_norm(u_vecs, ord=2, dim=-1)
        i_norms = torch.linalg.vector_norm(i_vecs, ord=2, dim=-1)
        assert torch.allclose(u_norms, torch.ones(batch_size), atol=1e-5)
        assert torch.allclose(i_norms, torch.ones(batch_size), atol=1e-5)

    def test_training_reduces_loss_and_beats_random_baseline(self) -> None:
        bundle = MockFoodDataset(
            MockDatasetConfig(
                num_users=120,
                num_restaurants=60,
                num_interactions=2500,
                seed=42,
            )
        ).load()
        trainer = TwoTowerTrainer(
            TrainingConfig(
                epochs=12,
                batch_size=128,
                learning_rate=3e-3,
                embedding_dim=32,
                hidden_dim=64,
                eval_k=10,
                seed=42,
            )
        )

        result = trainer.train(bundle)

        # Gradient flow check: final loss must be clearly lower than initial loss
        assert result.loss_history[-1] < result.loss_history[0]

        # Retrieval quality check: must beat both random and popularity baselines
        assert result.val_metrics.recall_at_k > result.random_baseline.recall_at_k
        assert result.val_metrics.ndcg_at_k > result.random_baseline.ndcg_at_k
        assert result.val_metrics.recall_at_k > result.popularity_baseline.recall_at_k
        assert result.ranked_val_metrics.recall_at_k > result.random_baseline.recall_at_k
        assert result.ranked_val_metrics.ndcg_at_k > result.random_baseline.ndcg_at_k

    def test_logq_correction_changes_loss_when_popularity_is_skewed(self) -> None:
        seed_everything(42)
        cfg = TwoTowerConfig(num_users=10, num_restaurants=10, num_cuisines=5, embedding_dim=8)
        model = TwoTowerModel(cfg)
        u_vecs = torch.nn.functional.normalize(torch.randn(4, 8), p=2, dim=-1)
        i_vecs = torch.nn.functional.normalize(torch.randn(4, 8), p=2, dim=-1)

        loss_plain = model.compute_in_batch_loss(u_vecs, i_vecs)
        skewed_log_probs = torch.log(torch.tensor([0.70, 0.20, 0.08, 0.02]))
        loss_logq = model.compute_in_batch_loss(u_vecs, i_vecs, item_log_probs=skewed_log_probs)

        assert torch.isfinite(loss_logq)
        assert not torch.isclose(loss_plain, loss_logq)
