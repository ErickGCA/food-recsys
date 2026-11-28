"""Offline training loop for the Two-Tower neural network."""

import random
from dataclasses import dataclass

import numpy as np
import torch

from food_recsys.domain.entities import DatasetBundle, Interaction, Restaurant, User
from food_recsys.infrastructure.ml.metrics import RetrievalMetrics, evaluate_retrieval
from food_recsys.infrastructure.ml.preprocessing import FeatureEncoder, temporal_train_val_split
from food_recsys.infrastructure.ml.two_tower import TwoTowerConfig, TwoTowerModel


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters controlling the offline Two-Tower training run."""

    epochs: int = 12
    batch_size: int = 128
    learning_rate: float = 3e-3
    embedding_dim: int = 64
    hidden_dim: int = 64
    temperature: float = 0.07
    use_logq_correction: bool = True
    val_ratio: float = 0.2
    eval_k: int = 10
    seed: int = 42


@dataclass(frozen=True)
class TrainingResult:
    """Outputs produced by a completed Two-Tower training run."""

    model: TwoTowerModel
    encoder: FeatureEncoder
    loss_history: list[float]
    val_metrics: RetrievalMetrics
    random_baseline: RetrievalMetrics


class TwoTowerTrainer:
    """Trains a TwoTowerModel on canonical DatasetBundles and evaluates Recall@K/NDCG@K."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self._config = config or TrainingConfig()

    def train(self, bundle: DatasetBundle) -> TrainingResult:
        seed_everything(self._config.seed)
        train_interactions, val_interactions = temporal_train_val_split(
            bundle.interactions,
            val_ratio=self._config.val_ratio,
        )

        encoder = FeatureEncoder().fit(bundle.users, bundle.restaurants)
        model_config = TwoTowerConfig(
            num_users=encoder.num_users,
            num_restaurants=encoder.num_restaurants,
            num_cuisines=encoder.num_cuisines,
            hidden_dim=self._config.hidden_dim,
            embedding_dim=self._config.embedding_dim,
            temperature=self._config.temperature,
        )
        model = TwoTowerModel(model_config)
        optimizer = torch.optim.Adam(model.parameters(), lr=self._config.learning_rate)

        users_by_id = {u.user_id: u for u in bundle.users}
        restaurants_by_id = {r.restaurant_id: r for r in bundle.restaurants}

        u_idx, u_cuis, u_cont, r_idx, r_cuis, r_cont = self._build_tensors(
            train_interactions, users_by_id, restaurants_by_id, encoder
        )
        # Estimate item sampling log-probabilities strictly on the training split (no leakage)
        item_counts = torch.bincount(r_idx, minlength=encoder.num_restaurants).float()
        item_probs = (item_counts / max(float(r_idx.numel()), 1.0)).clamp(min=1e-8)
        item_log_prob_table = torch.log(item_probs)  # (num_restaurants,)

        num_samples = u_idx.size(0)
        loss_history: list[float] = []

        model.train()
        for _epoch in range(self._config.epochs):
            perm = torch.randperm(num_samples)
            epoch_loss = 0.0
            num_batches = 0

            for start in range(0, num_samples, self._config.batch_size):
                batch_ids = perm[start : start + self._config.batch_size]
                if batch_ids.numel() < 2:
                    continue

                optimizer.zero_grad()
                user_vecs = model.encode_user(
                    u_idx[batch_ids], u_cuis[batch_ids], u_cont[batch_ids]
                )  # (B, D)
                batch_r_idx = r_idx[batch_ids]
                item_vecs = model.encode_item(
                    batch_r_idx, r_cuis[batch_ids], r_cont[batch_ids]
                )  # (B, D)
                batch_log_probs = (
                    item_log_prob_table[batch_r_idx] if self._config.use_logq_correction else None
                )
                loss = model.compute_in_batch_loss(
                    user_vecs, item_vecs, item_log_probs=batch_log_probs
                )
                loss.backward()  # type: ignore[no-untyped-call]
                optimizer.step()

                epoch_loss += float(loss.item())
                num_batches += 1

            loss_history.append(epoch_loss / max(num_batches, 1))

        val_metrics, baseline_metrics = self._evaluate(
            model, encoder, bundle.restaurants, users_by_id, val_interactions
        )

        return TrainingResult(
            model=model,
            encoder=encoder,
            loss_history=loss_history,
            val_metrics=val_metrics,
            random_baseline=baseline_metrics,
        )

    def _build_tensors(
        self,
        interactions: list[Interaction],
        users_by_id: dict[str, User],
        restaurants_by_id: dict[str, Restaurant],
        encoder: FeatureEncoder,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        user_ids: list[int] = []
        user_cuisines: list[int] = []
        user_cont: list[tuple[float, float, float, float, float]] = []
        rest_ids: list[int] = []
        rest_cuisines: list[int] = []
        rest_cont: list[tuple[float, float, float]] = []

        for inter in interactions:
            u_enc = encoder.encode_user_context(
                users_by_id[inter.user_id],
                hour_of_day=inter.hour_of_day,
                day_of_week=inter.day_of_week,
            )
            r_enc = encoder.encode_restaurant(restaurants_by_id[inter.restaurant_id])
            user_ids.append(u_enc.user_idx)
            user_cuisines.append(u_enc.cuisine_idx)
            user_cont.append(u_enc.continuous)
            rest_ids.append(r_enc.restaurant_idx)
            rest_cuisines.append(r_enc.cuisine_idx)
            rest_cont.append(r_enc.continuous)

        return (
            torch.tensor(user_ids, dtype=torch.long),
            torch.tensor(user_cuisines, dtype=torch.long),
            torch.tensor(user_cont, dtype=torch.float32),
            torch.tensor(rest_ids, dtype=torch.long),
            torch.tensor(rest_cuisines, dtype=torch.long),
            torch.tensor(rest_cont, dtype=torch.float32),
        )

    def _evaluate(
        self,
        model: TwoTowerModel,
        encoder: FeatureEncoder,
        restaurants: list[Restaurant],
        users_by_id: dict[str, User],
        val_interactions: list[Interaction],
    ) -> tuple[RetrievalMetrics, RetrievalMetrics]:
        model.eval()
        catalog_ids = [r.restaurant_id for r in restaurants]
        with torch.no_grad():
            enc_items = [encoder.encode_restaurant(r) for r in restaurants]
            item_vecs = model.encode_item(
                torch.tensor([e.restaurant_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.cuisine_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.continuous for e in enc_items], dtype=torch.float32),
            )  # (N_items, D)

            def recommend_with_model(inter: Interaction, k: int) -> list[str]:
                u_enc = encoder.encode_user_context(
                    users_by_id[inter.user_id],
                    hour_of_day=inter.hour_of_day,
                    day_of_week=inter.day_of_week,
                )
                u_vec = model.encode_user(
                    torch.tensor([u_enc.user_idx], dtype=torch.long),
                    torch.tensor([u_enc.cuisine_idx], dtype=torch.long),
                    torch.tensor([u_enc.continuous], dtype=torch.float32),
                )  # (1, D)
                scores = torch.matmul(u_vec, item_vecs.T).squeeze(0)  # (N_items,)
                top_indices = torch.topk(scores, k=min(k, len(catalog_ids))).indices.tolist()
                return [catalog_ids[i] for i in top_indices]

            val_metrics = evaluate_retrieval(
                recommend_with_model, val_interactions, k=self._config.eval_k
            )

        rng = random.Random(self._config.seed)

        def recommend_random(_inter: Interaction, k: int) -> list[str]:
            return rng.sample(catalog_ids, k=min(k, len(catalog_ids)))

        baseline_metrics = evaluate_retrieval(
            recommend_random, val_interactions, k=self._config.eval_k
        )
        return val_metrics, baseline_metrics
