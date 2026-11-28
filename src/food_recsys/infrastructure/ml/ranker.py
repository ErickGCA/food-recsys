"""Stage-2 Cross-Feature Ranking model (PyTorch MLP) implementing CandidateRanker.

Why a Stage-2 Ranker?
Stage-1 Two-Tower + FAISS scales to millions of items via dot product, but cannot
model direct (user, item) interaction features such as how many times THIS user
has previously ordered THIS specific item. Stage-2 re-scores only the Top-N
filtered candidates (e.g., 50) using 6 cross-features:
  1. Stage-1 cosine retrieval score
  2. Exact cuisine/department match (0 or 1)
  3. Normalized ticket vs. restaurant price-tier gap
  4. Normalized restaurant rating
  5. Log historical (user, item) reorder count (from training split only)
  6. Log global item popularity (from training split only)
"""

import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.nn as nn

from food_recsys.domain.entities import Interaction, Recommendation, Restaurant, User

CROSS_FEATURE_DIM = 6
_EXPECTED_TICKET_BY_TIER: dict[int, float] = {1: 25.0, 2: 45.0, 3: 75.0, 4: 120.0}


class _RankerMLP(nn.Module):
    """Lightweight 2-hidden-layer MLP producing a relevance logit per candidate."""

    def __init__(self, input_dim: int = CROSS_FEATURE_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x).squeeze(-1)  # (B,)
        return out


class CrossFeatureRanker:
    """Stage-2 ranker conforming to domain.ports.CandidateRanker."""

    def __init__(self) -> None:
        self._mlp = _RankerMLP()
        self._user_item_counts: dict[tuple[str, str], int] = {}
        self._item_counts: dict[str, int] = {}

    def fit(
        self,
        train_interactions: Sequence[Interaction],
        users_by_id: dict[str, User],
        restaurants_by_id: dict[str, Restaurant],
        stage1_score_fn: Callable[[Interaction, str], float],
        history_interactions: Sequence[Interaction] | None = None,
        epochs: int = 6,
        negatives_per_pos: int = 3,
        learning_rate: float = 5e-3,
        seed: int = 42,
    ) -> "CrossFeatureRanker":
        """Train Stage-2 ranker on out-of-fold Stage-1 scores (zero stacking leakage).

        When `history_interactions` is provided (from Stage-1 train), historical
        affinity/popularity counts come strictly from the past relative to
        `train_interactions` (Stage-2 train), matching online serving exactly.
        """
        rng = random.Random(seed)
        torch.manual_seed(seed)

        using_separate_history = history_interactions is not None
        stats_source = (
            history_interactions if history_interactions is not None else train_interactions
        )

        ui_counter: Counter[tuple[str, str]] = Counter()
        item_counter: Counter[str] = Counter()
        for inter in stats_source:
            ui_counter[(inter.user_id, inter.restaurant_id)] += 1
            item_counter[inter.restaurant_id] += 1
        self._user_item_counts = dict(ui_counter)
        self._item_counts = dict(item_counter)

        all_item_ids = list(restaurants_by_id.keys())
        features: list[list[float]] = []
        labels: list[float] = []

        # Cap samples for fast deterministic CPU training while preserving full stats above
        sampled_interactions = (
            list(train_interactions)
            if len(train_interactions) <= 4000
            else rng.sample(list(train_interactions), k=4000)
        )

        for inter in sampled_interactions:
            user = users_by_id[inter.user_id]
            pos_rest = restaurants_by_id[inter.restaurant_id]
            pos_score = stage1_score_fn(inter, inter.restaurant_id)
            features.append(
                self._extract_features(
                    user,
                    pos_rest,
                    pos_score,
                    decrement_pos=not using_separate_history,
                )
            )
            labels.append(1.0)

            for _ in range(negatives_per_pos):
                neg_id = rng.choice(all_item_ids)
                if neg_id == inter.restaurant_id:
                    continue
                neg_rest = restaurants_by_id[neg_id]
                neg_score = stage1_score_fn(inter, neg_id)
                features.append(
                    self._extract_features(user, neg_rest, neg_score, decrement_pos=False)
                )
                labels.append(0.0)

        x_tensor = torch.tensor(features, dtype=torch.float32)  # (N, 6)
        y_tensor = torch.tensor(labels, dtype=torch.float32)  # (N,)

        optimizer = torch.optim.Adam(self._mlp.parameters(), lr=learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        batch_size = 256

        self._mlp.train()
        for _ in range(epochs):
            perm = torch.randperm(x_tensor.size(0))
            for start in range(0, x_tensor.size(0), batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                logits = self._mlp(x_tensor[idx])  # (B,)
                loss = criterion(logits, y_tensor[idx])
                loss.backward()
                optimizer.step()

        self._mlp.eval()
        return self

    def update_history_stats(self, interactions: Sequence[Interaction]) -> None:
        """Refresh historical (user, item) and popularity counters without retraining MLP."""
        ui_counter: Counter[tuple[str, str]] = Counter()
        item_counter: Counter[str] = Counter()
        for inter in interactions:
            ui_counter[(inter.user_id, inter.restaurant_id)] += 1
            item_counter[inter.restaurant_id] += 1
        self._user_item_counts = dict(ui_counter)
        self._item_counts = dict(item_counter)

    def rank(
        self,
        user: User,
        candidates: Sequence[Recommendation],
        hour_of_day: int,
        day_of_week: int,
    ) -> list[Recommendation]:
        """Re-score Stage-1 candidates with the trained MLP and sort descending."""
        if not candidates:
            return []
        del hour_of_day, day_of_week  # Already encoded in Stage-1 retrieval score

        feature_rows = [
            self._extract_features(user, rec.restaurant, rec.score, decrement_pos=False)
            for rec in candidates
        ]
        x_tensor = torch.tensor(feature_rows, dtype=torch.float32)  # (K, 6)
        self._mlp.eval()
        with torch.no_grad():
            probs: list[float] = torch.sigmoid(self._mlp(x_tensor)).tolist()  # (K,)

        reranked = [
            Recommendation(restaurant=rec.restaurant, score=float(prob))
            for rec, prob in zip(candidates, probs, strict=True)
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked

    def explain_candidate(
        self,
        user: User,
        restaurant: Restaurant,
        retrieval_score: float,
    ) -> dict[str, float]:
        """Return named cross-feature values explaining a candidate's Stage-2 input."""
        vals = self._extract_features(user, restaurant, retrieval_score, decrement_pos=False)
        return {
            "retrieval_score": round(vals[0], 4),
            "cuisine_match": round(vals[1], 4),
            "price_gap": round(vals[2], 4),
            "rating_norm": round(vals[3], 4),
            "user_item_affinity": round(vals[4], 4),
            "item_popularity": round(vals[5], 4),
        }

    def save(self, path: Path) -> None:
        """Persist MLP weights and cross-feature statistics."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self._mlp.state_dict(),
                "user_item_counts": self._user_item_counts,
                "item_counts": self._item_counts,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "CrossFeatureRanker":
        """Restore a persisted CrossFeatureRanker from disk."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        ranker = cls()
        ranker._mlp.load_state_dict(payload["state_dict"])
        ranker._user_item_counts = dict(payload["user_item_counts"])
        ranker._item_counts = dict(payload["item_counts"])
        ranker._mlp.eval()
        return ranker

    def _extract_features(
        self,
        user: User,
        restaurant: Restaurant,
        retrieval_score: float,
        decrement_pos: bool,
    ) -> list[float]:
        cuisine_match = 1.0 if user.preferred_cuisine == restaurant.cuisine else 0.0
        expected_ticket = _EXPECTED_TICKET_BY_TIER.get(restaurant.price_tier, 50.0)
        price_gap = abs(user.avg_ticket - expected_ticket) / 100.0
        rating_norm = (restaurant.rating - 1.0) / 4.0

        raw_ui = self._user_item_counts.get((user.user_id, restaurant.restaurant_id), 0)
        if decrement_pos:
            raw_ui = max(0, raw_ui - 1)
        ui_affinity = math.log1p(raw_ui) / 3.0

        raw_pop = self._item_counts.get(restaurant.restaurant_id, 0)
        pop_norm = math.log1p(raw_pop) / 10.0

        return [
            retrieval_score,
            cuisine_match,
            price_gap,
            rating_norm,
            ui_affinity,
            pop_norm,
        ]
