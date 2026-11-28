"""Offline retrieval metrics: Recall@K and NDCG@K.

Intuition:
- Recall@K: Did the restaurant the user actually ordered appear in our Top-K?
  (1.0 if yes, 0.0 if no, averaged across all validation orders.)
- NDCG@K (Normalized Discounted Cumulative Gain): Rewards placing the true
  restaurant closer to rank #1 rather than rank #10 (score = 1 / log2(rank + 1)).
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from food_recsys.domain.entities import Interaction


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregated offline evaluation metrics over a validation set."""

    k: int
    recall_at_k: float
    ndcg_at_k: float
    num_samples: int


def recall_at_k(recommended_ids: Sequence[str], target_id: str, k: int = 10) -> float:
    """Return 1.0 if target_id appears in the top-k recommendations, else 0.0."""
    return 1.0 if target_id in recommended_ids[:k] else 0.0


def ndcg_at_k(recommended_ids: Sequence[str], target_id: str, k: int = 10) -> float:
    """Return discounted ranking score (1.0 at rank 1, decaying logarithmically)."""
    for rank_idx, item_id in enumerate(recommended_ids[:k], start=1):
        if item_id == target_id:
            return 1.0 / math.log2(rank_idx + 1)
    return 0.0


def evaluate_retrieval(
    recommend_fn: Callable[[Interaction, int], Sequence[str]],
    interactions: Sequence[Interaction],
    k: int = 10,
) -> RetrievalMetrics:
    """Compute average Recall@K and NDCG@K across validation interactions."""
    if not interactions:
        return RetrievalMetrics(k=k, recall_at_k=0.0, ndcg_at_k=0.0, num_samples=0)

    total_recall = 0.0
    total_ndcg = 0.0
    for interaction in interactions:
        recs = recommend_fn(interaction, k)
        total_recall += recall_at_k(recs, interaction.restaurant_id, k=k)
        total_ndcg += ndcg_at_k(recs, interaction.restaurant_id, k=k)

    count = len(interactions)
    return RetrievalMetrics(
        k=k,
        recall_at_k=total_recall / count,
        ndcg_at_k=total_ndcg / count,
        num_samples=count,
    )
