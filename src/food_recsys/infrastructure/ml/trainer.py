"""Offline training loop for the Two-Tower neural network."""

import random
from collections import Counter, defaultdict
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
from food_recsys.infrastructure.ml.preprocessing import (
    UNK_IDX,
    FeatureEncoder,
    build_leak_free_profiles,
    temporal_three_way_split,
)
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
    ranker_val_ratio: float = 0.2
    val_ratio: float = 0.2
    user_id_dropout: float = 0.15
    recompute_profiles_from_train: bool = True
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
    personal_history_baseline: RetrievalMetrics
    random_baseline: RetrievalMetrics
    discovery_val_metrics: RetrievalMetrics
    cold_start_val_metrics: RetrievalMetrics
    epoch_snapshots: list[EpochSnapshot] = field(default_factory=list)


class TwoTowerTrainer:
    """Trains a TwoTowerModel on canonical DatasetBundles and evaluates Recall@K/NDCG@K."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self._config = config or TrainingConfig()

    def train(self, bundle: DatasetBundle) -> TrainingResult:
        seed_everything(self._config.seed)
        stage1_train, stage2_train, test_interactions = temporal_three_way_split(
            bundle.interactions,
            ranker_ratio=self._config.ranker_val_ratio,
            test_ratio=self._config.val_ratio,
        )

        if self._config.recompute_profiles_from_train:
            users, restaurants = build_leak_free_profiles(
                bundle.users, bundle.restaurants, stage1_train
            )
        else:
            users, restaurants = list(bundle.users), list(bundle.restaurants)

        # Fit encoder strictly on users observed in stage1_train so truly unseen users
        # map to the trained UNK_IDX (0) cold-start embedding instead of random rows.
        stage1_user_ids = {inter.user_id for inter in stage1_train}
        stage1_users = [u for u in users if u.user_id in stage1_user_ids]
        encoder = FeatureEncoder().fit(stage1_users, restaurants)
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

        users_by_id = {u.user_id: u for u in users}
        restaurants_by_id = {r.restaurant_id: r for r in restaurants}

        u_idx, u_cuis, u_cont, r_idx, r_cuis, r_cont = self._build_tensors(
            stage1_train, users_by_id, restaurants_by_id, encoder
        )
        # Estimate item sampling log-probabilities strictly on stage1_train (no leakage)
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
                model, encoder, restaurants, users_by_id, test_interactions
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
                batch_u_idx = u_idx[batch_ids].clone()
                if self._config.user_id_dropout > 0.0:
                    drop_mask = torch.rand(batch_u_idx.size(0)) < self._config.user_id_dropout
                    batch_u_idx[drop_mask] = UNK_IDX

                user_vecs = model.encode_user(
                    batch_u_idx, u_cuis[batch_ids], u_cont[batch_ids]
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

        epoch_snapshots = self._project_snapshots_shared_pca(raw_snapshots, restaurants)

        (
            ranker,
            val_metrics,
            ranked_val_metrics,
            pop_metrics,
            personal_hist_metrics,
            baseline_metrics,
            discovery_metrics,
            cold_start_metrics,
        ) = self._evaluate(
            model,
            encoder,
            restaurants,
            users_by_id,
            restaurants_by_id,
            stage1_train,
            stage2_train,
            test_interactions,
        )

        return TrainingResult(
            model=model,
            ranker=ranker,
            encoder=encoder,
            loss_history=loss_history,
            val_metrics=val_metrics,
            ranked_val_metrics=ranked_val_metrics,
            popularity_baseline=pop_metrics,
            personal_history_baseline=personal_hist_metrics,
            random_baseline=baseline_metrics,
            discovery_val_metrics=discovery_metrics,
            cold_start_val_metrics=cold_start_metrics,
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
        stage1_train: list[Interaction],
        stage2_train: list[Interaction],
        test_interactions: list[Interaction],
    ) -> tuple[
        CrossFeatureRanker,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
        RetrievalMetrics,
    ]:
        model.eval()
        catalog_ids = [r.restaurant_id for r in restaurants]
        id_to_pos = {rid: idx for idx, rid in enumerate(catalog_ids)}

        # True zero-history cold-start user: UNK user_id, UNK cuisine, global mean ticket
        zero_history_user = User(
            user_id="__cold_start__",
            avg_ticket=max(1.0, round(encoder.ticket_mean, 2)),
            preferred_cuisine="unknown",
        )

        with torch.no_grad():
            enc_items = [encoder.encode_restaurant(r) for r in restaurants]
            item_vecs = model.encode_item(
                torch.tensor([e.restaurant_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.cuisine_idx for e in enc_items], dtype=torch.long),
                torch.tensor([e.continuous for e in enc_items], dtype=torch.float32),
            )  # (N_items, D)

            def score_user_all_items(
                inter: Interaction, true_cold_start: bool = False
            ) -> torch.Tensor:
                user_obj = zero_history_user if true_cold_start else users_by_id[inter.user_id]
                u_enc = encoder.encode_user_context(
                    user_obj,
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

        # Train Stage-2 strictly on out-of-fold `stage2_train` using past `stage1_train` stats
        ranker = CrossFeatureRanker().fit(
            train_interactions=stage2_train,
            users_by_id=users_by_id,
            restaurants_by_id=restaurants_by_id,
            stage1_score_fn=stage1_score_pair,
            history_interactions=stage1_train,
            seed=self._config.seed,
        )
        # Refresh online feature-store counters with stage1+stage2 (strictly before test)
        prior_interactions = stage1_train + stage2_train
        ranker.update_history_stats(prior_interactions)

        # Track items already ordered by each user prior to test (for filtered Discovery)
        seen_by_user: dict[str, set[str]] = defaultdict(set)
        user_item_freq: dict[str, Counter[str]] = defaultdict(Counter)
        for inter in prior_interactions:
            seen_by_user[inter.user_id].add(inter.restaurant_id)
            user_item_freq[inter.user_id][inter.restaurant_id] += 1

        with torch.no_grad():

            def recommend_stage1(inter: Interaction, k: int) -> list[str]:
                scores = score_user_all_items(inter, true_cold_start=False)
                top_indices = torch.topk(scores, k=min(k, len(catalog_ids))).indices.tolist()
                return [catalog_ids[i] for i in top_indices]

            def recommend_cold_start(inter: Interaction, k: int) -> list[str]:
                # True zero-history user: only session context (hour, day) is known
                scores = score_user_all_items(inter, true_cold_start=True)
                top_indices = torch.topk(scores, k=min(k, len(catalog_ids))).indices.tolist()
                return [catalog_ids[i] for i in top_indices]

            def recommend_two_stage(
                inter: Interaction, k: int, exclude_seen: bool = False
            ) -> list[str]:
                scores = score_user_all_items(inter, true_cold_start=False)
                seen_items = seen_by_user.get(inter.user_id, set()) if exclude_seen else set()
                candidate_k = min(
                    max(k * 5, 50) + len(seen_items),
                    len(catalog_ids),
                )
                top_vals, top_idxs = torch.topk(scores, k=candidate_k)
                stage1_recs: list[Recommendation] = []
                included: set[str] = set()
                for i, v in zip(top_idxs.tolist(), top_vals.tolist(), strict=True):
                    rid = catalog_ids[i]
                    if rid in seen_items:
                        continue
                    stage1_recs.append(
                        Recommendation(restaurant=restaurants_by_id[rid], score=float(v))
                    )
                    included.add(rid)

                # Multi-Source Candidate Generation: merge personal history into Stage-2 pool
                if not exclude_seen:
                    for rid, _cnt in user_item_freq[inter.user_id].most_common(20):
                        if rid not in included and rid in id_to_pos:
                            cos_score = float(scores[id_to_pos[rid]].item())
                            stage1_recs.append(
                                Recommendation(
                                    restaurant=restaurants_by_id[rid],
                                    score=cos_score,
                                )
                            )
                            included.add(rid)

                reranked = ranker.rank(
                    user=users_by_id[inter.user_id],
                    candidates=stage1_recs,
                    hour_of_day=inter.hour_of_day,
                    day_of_week=inter.day_of_week,
                )
                return [r.restaurant.restaurant_id for r in reranked[:k]]

            val_metrics = evaluate_retrieval(
                recommend_stage1, test_interactions, k=self._config.eval_k
            )
            ranked_val_metrics = evaluate_retrieval(
                lambda inter, k: recommend_two_stage(inter, k, exclude_seen=False),
                test_interactions,
                k=self._config.eval_k,
            )
            cold_start_metrics = evaluate_retrieval(
                recommend_cold_start, test_interactions, k=self._config.eval_k
            )

            # Filtered Discovery: test pairs NEVER seen before test, excluding already-ordered
            # items from the candidate list before cutting Top-K (no silent fallback if empty).
            discovery_interactions = [
                i
                for i in test_interactions
                if i.restaurant_id not in seen_by_user.get(i.user_id, set())
            ]
            discovery_metrics = evaluate_retrieval(
                lambda inter, k: recommend_two_stage(inter, k, exclude_seen=True),
                discovery_interactions,
                k=self._config.eval_k,
            )

        # Global popularity baseline (from stage1+stage2)
        pop_counts = Counter(inter.restaurant_id for inter in prior_interactions)
        popular_ids = [rid for rid, _cnt in pop_counts.most_common()]
        if len(popular_ids) < len(catalog_ids):
            seen = set(popular_ids)
            popular_ids.extend(rid for rid in catalog_ids if rid not in seen)

        def recommend_popular(_inter: Interaction, k: int) -> list[str]:
            return popular_ids[: min(k, len(popular_ids))]

        pop_metrics = evaluate_retrieval(
            recommend_popular, test_interactions, k=self._config.eval_k
        )

        # Personal History baseline: user's own most-ordered items, backfilled with popularity
        def recommend_personal_history(inter: Interaction, k: int) -> list[str]:
            user_top = [rid for rid, _cnt in user_item_freq[inter.user_id].most_common(k)]
            if len(user_top) < k:
                chosen = set(user_top)
                for rid in popular_ids:
                    if rid not in chosen:
                        user_top.append(rid)
                        chosen.add(rid)
                        if len(user_top) >= k:
                            break
            return user_top[:k]

        personal_hist_metrics = evaluate_retrieval(
            recommend_personal_history, test_interactions, k=self._config.eval_k
        )

        rng = random.Random(self._config.seed)

        def recommend_random(_inter: Interaction, k: int) -> list[str]:
            return rng.sample(catalog_ids, k=min(k, len(catalog_ids)))

        baseline_metrics = evaluate_retrieval(
            recommend_random, test_interactions, k=self._config.eval_k
        )
        return (
            ranker,
            val_metrics,
            ranked_val_metrics,
            pop_metrics,
            personal_hist_metrics,
            baseline_metrics,
            discovery_metrics,
            cold_start_metrics,
        )
