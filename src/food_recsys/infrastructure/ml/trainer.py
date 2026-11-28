"""Offline training loop for the Two-Tower neural network."""

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from food_recsys.domain.entities import (
    DatasetBundle,
    Interaction,
    Recommendation,
    Restaurant,
    User,
)
from food_recsys.infrastructure.ml.metrics import RetrievalMetrics, evaluate_retrieval
from food_recsys.infrastructure.ml.preprocessing import FeatureEncoder, temporal_train_val_split
from food_recsys.infrastructure.ml.ranker import CrossFeatureRanker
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
    snapshot_epochs: tuple[int, ...] = (0, 1, 3, 6, 12)
    capture_snapshots: bool = True


@dataclass(frozen=True)
class EpochPoint:
    """2D PCA coordinate of a catalog item at a specific training epoch."""

    restaurant_id: str
    name: str
    cuisine: str
    x: float
    y: float


@dataclass(frozen=True)
class EpochSnapshot:
    """Persisted checkpoint capturing embedding geometry and metrics at an epoch."""

    epoch: int
    train_loss: float
    recall_at_k: float
    ndcg_at_k: float
    points: list[EpochPoint]


@dataclass(frozen=True)
class TrainingResult:
    """Outputs produced by a completed Two-Stage (Retrieval + Ranking) training run."""

    model: TwoTowerModel
    ranker: CrossFeatureRanker
    encoder: FeatureEncoder
    loss_history: list[float]
    val_metrics: RetrievalMetrics
    ranked_val_metrics: RetrievalMetrics
    popularity_baseline: RetrievalMetrics
    random_baseline: RetrievalMetrics
    epoch_snapshots: list[EpochSnapshot] = field(default_factory=list)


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

        target_snapshots: set[int] = set()
        if self._config.capture_snapshots:
            target_snapshots = {
                e for e in self._config.snapshot_epochs if 0 <= e <= self._config.epochs
            }
            target_snapshots.add(0)
            target_snapshots.add(self._config.epochs)

        raw_snapshots: list[tuple[int, float, float, float, NDArray[np.float32]]] = []

        def _capture(epoch_num: int, train_loss: float) -> None:
            if epoch_num not in target_snapshots:
                return
            vecs, metrics = self._snapshot_stage1(
                model, encoder, bundle.restaurants, users_by_id, val_interactions
            )
            raw_snapshots.append(
                (epoch_num, train_loss, metrics.recall_at_k, metrics.ndcg_at_k, vecs)
            )
            model.train()

        # Epoch 0: untrained random weights before any gradient updates
        _capture(0, 0.0)

        model.train()
        for epoch_idx in range(1, self._config.epochs + 1):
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

            avg_loss = epoch_loss / max(num_batches, 1)
            loss_history.append(avg_loss)
            _capture(epoch_idx, avg_loss)

        epoch_snapshots = self._project_snapshots_shared_pca(raw_snapshots, bundle.restaurants)

        ranker, val_metrics, ranked_val_metrics, pop_metrics, baseline_metrics = self._evaluate(
            model,
            encoder,
            bundle.restaurants,
            users_by_id,
            restaurants_by_id,
            train_interactions,
            val_interactions,
        )

        return TrainingResult(
            model=model,
            ranker=ranker,
            encoder=encoder,
            loss_history=loss_history,
            val_metrics=val_metrics,
            ranked_val_metrics=ranked_val_metrics,
            popularity_baseline=pop_metrics,
            random_baseline=baseline_metrics,
            epoch_snapshots=epoch_snapshots,
        )

    def _snapshot_stage1(
        self,
        model: TwoTowerModel,
        encoder: FeatureEncoder,
        restaurants: list[Restaurant],
        users_by_id: dict[str, User],
        val_interactions: list[Interaction],
    ) -> tuple[NDArray[np.float32], RetrievalMetrics]:
        """Encode all items and compute Stage-1 retrieval metrics at the current epoch."""
        model.eval()
        catalog_ids = [r.restaurant_id for r in restaurants]
        with torch.no_grad():
            enc_items = [encoder.encode_restaurant(r) for r in restaurants]
            item_vecs = model.encode_item(
                torch.tensor([e.restaurant_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.cuisine_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.continuous for e in enc_items], dtype=torch.float32),
            )  # (N_items, D)

            def recommend_stage1(inter: Interaction, k: int) -> list[str]:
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

            metrics = evaluate_retrieval(recommend_stage1, val_interactions, k=self._config.eval_k)
            vecs_np: NDArray[np.float32] = item_vecs.cpu().numpy().astype(np.float32)
        return vecs_np, metrics

    def _project_snapshots_shared_pca(
        self,
        raw_snapshots: list[tuple[int, float, float, float, NDArray[np.float32]]],
        restaurants: list[Restaurant],
    ) -> list[EpochSnapshot]:
        """Project every epoch snapshot onto the final epoch's 2D PCA basis.

        Sharing a single PCA basis prevents SVD sign flips across epochs so
        clusters visibly self-organize smoothly from Epoch 0 to the final epoch.
        """
        if not raw_snapshots or len(restaurants) < 2:
            return []
        final_matrix = raw_snapshots[-1][4]  # (N, D)
        mean = final_matrix.mean(axis=0)
        _, _, vt = np.linalg.svd(final_matrix - mean, full_matrices=False)
        components = vt[:2]  # (2, D)

        projected: list[EpochSnapshot] = []
        for epoch_num, train_loss, recall_k, ndcg_k, matrix in raw_snapshots:
            coords = (matrix - mean) @ components.T  # (N, 2)
            points = [
                EpochPoint(
                    restaurant_id=rest.restaurant_id,
                    name=rest.name,
                    cuisine=rest.cuisine,
                    x=round(float(coords[i, 0]), 4),
                    y=round(float(coords[i, 1]), 4),
                )
                for i, rest in enumerate(restaurants)
            ]
            projected.append(
                EpochSnapshot(
                    epoch=epoch_num,
                    train_loss=round(train_loss, 4),
                    recall_at_k=round(recall_k, 4),
                    ndcg_at_k=round(ndcg_k, 4),
                    points=points,
                )
            )
        return projected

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
        restaurants_by_id: dict[str, Restaurant],
        train_interactions: list[Interaction],
        val_interactions: list[Interaction],
    ) -> tuple[
        CrossFeatureRanker,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
    ]:
        model.eval()
        catalog_ids = [r.restaurant_id for r in restaurants]
        id_to_pos = {rid: idx for idx, rid in enumerate(catalog_ids)}

        with torch.no_grad():
            enc_items = [encoder.encode_restaurant(r) for r in restaurants]
            item_vecs = model.encode_item(
                torch.tensor([e.restaurant_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.cuisine_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.continuous for e in enc_items], dtype=torch.float32),
            )  # (N_items, D)

            def score_user_all_items(inter: Interaction) -> torch.Tensor:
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
                return torch.matmul(u_vec, item_vecs.T).squeeze(0)  # (N_items,)

            def stage1_score_pair(inter: Interaction, restaurant_id: str) -> float:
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
                item_vec = item_vecs[id_to_pos[restaurant_id]]  # (D,)
                return float(torch.dot(u_vec.squeeze(0), item_vec).item())

        ranker = CrossFeatureRanker().fit(
            train_interactions=train_interactions,
            users_by_id=users_by_id,
            restaurants_by_id=restaurants_by_id,
            stage1_score_fn=stage1_score_pair,
            seed=self._config.seed,
        )

        with torch.no_grad():

            def recommend_stage1(inter: Interaction, k: int) -> list[str]:
                scores = score_user_all_items(inter)
                top_indices = torch.topk(scores, k=min(k, len(catalog_ids))).indices.tolist()
                return [catalog_ids[i] for i in top_indices]

            def recommend_two_stage(inter: Interaction, k: int) -> list[str]:
                scores = score_user_all_items(inter)
                candidate_k = min(max(k * 5, 50), len(catalog_ids))
                top_vals, top_idxs = torch.topk(scores, k=candidate_k)
                stage1_recs = [
                    Recommendation(
                        restaurant=restaurants_by_id[catalog_ids[i]],
                        score=float(v),
                    )
                    for i, v in zip(top_idxs.tolist(), top_vals.tolist(), strict=True)
                ]
                reranked = ranker.rank(
                    user=users_by_id[inter.user_id],
                    candidates=stage1_recs,
                    hour_of_day=inter.hour_of_day,
                    day_of_week=inter.day_of_week,
                )
                return [r.restaurant.restaurant_id for r in reranked[:k]]

            val_metrics = evaluate_retrieval(
                recommend_stage1, val_interactions, k=self._config.eval_k
            )
            ranked_val_metrics = evaluate_retrieval(
                recommend_two_stage, val_interactions, k=self._config.eval_k
            )

        # Popularity baseline: always recommend globally most frequent training items
        pop_counts = Counter(inter.restaurant_id for inter in train_interactions)
        popular_ids = [rid for rid, _cnt in pop_counts.most_common()]
        if len(popular_ids) < len(catalog_ids):
            seen = set(popular_ids)
            popular_ids.extend(rid for rid in catalog_ids if rid not in seen)

        def recommend_popular(_inter: Interaction, k: int) -> list[str]:
            return popular_ids[: min(k, len(popular_ids))]

        pop_metrics = evaluate_retrieval(recommend_popular, val_interactions, k=self._config.eval_k)

        rng = random.Random(self._config.seed)

        def recommend_random(_inter: Interaction, k: int) -> list[str]:
            return rng.sample(catalog_ids, k=min(k, len(catalog_ids)))

        baseline_metrics = evaluate_retrieval(
            recommend_random, val_interactions, k=self._config.eval_k
        )
        return ranker, val_metrics, ranked_val_metrics, pop_metrics, baseline_metrics
