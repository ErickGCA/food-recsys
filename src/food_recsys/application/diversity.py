"""Maximal Marginal Relevance (MMR) diversity re-ranking for online recommendations.

In food delivery RecSys, pure relevance ranking often produces filter bubbles
(e.g., 6 out of 8 slots from the same category). MMR iteratively selects the
next item maximizing:

    MMR(i) = (1 - diversity_lambda) * relevance_norm(i)
             - diversity_lambda * max_{j in Selected} similarity(i, j)

where:
- `diversity_lambda = 0.0` preserves pure Stage-2 relevance ranking.
- `diversity_lambda = 1.0` maximizes category/price exploration.
- `max_per_category` optionally enforces a hard cap per cuisine/department.
"""

from collections.abc import Sequence

from food_recsys.domain.entities import Recommendation, Restaurant


def _item_similarity(a: Restaurant, b: Restaurant) -> float:
    """Domain-level similarity in [0, 1] based on cuisine and price tier."""
    cuisine_sim = 0.85 if a.cuisine == b.cuisine else 0.0
    price_sim = 0.15 * (1.0 - abs(a.price_tier - b.price_tier) / 3.0)
    return min(1.0, cuisine_sim + price_sim)


def apply_mmr_reranking(
    candidates: Sequence[Recommendation],
    top_k: int,
    diversity_lambda: float = 0.0,
    max_per_category: int | None = None,
) -> list[Recommendation]:
    """Re-rank scored candidates with MMR diversity and optional category cap.

    Preserves the original `Recommendation.score` values so callers still see
    the model's predicted relevance alongside the diversified ordering.
    """
    if not candidates or top_k <= 0:
        return []

    lam = max(0.0, min(1.0, diversity_lambda))
    if lam == 0.0 and max_per_category is None:
        return list(candidates[:top_k])

    scores = [c.score for c in candidates]
    min_s, max_s = min(scores), max(scores)
    span = max_s - min_s
    norm_scores = [(s - min_s) / span if span > 1e-9 else 1.0 for s in scores]

    remaining = list(range(len(candidates)))
    selected: list[Recommendation] = []
    category_counts: dict[str, int] = {}

    while remaining and len(selected) < top_k:
        eligible = remaining
        if max_per_category is not None:
            under_cap = [
                idx
                for idx in remaining
                if category_counts.get(candidates[idx].restaurant.cuisine, 0) < max_per_category
            ]
            if under_cap:
                eligible = under_cap

        best_idx = eligible[0]
        if not selected or lam == 0.0:
            # First slot (or pure relevance with category cap): highest-scoring eligible item
            best_idx = max(eligible, key=lambda idx: norm_scores[idx])
        else:
            best_mmr = float("-inf")
            for idx in eligible:
                cand_rest = candidates[idx].restaurant
                max_sim = max(_item_similarity(cand_rest, s.restaurant) for s in selected)
                mmr_score = (1.0 - lam) * norm_scores[idx] - lam * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx

        chosen = candidates[best_idx]
        selected.append(chosen)
        cuisine = chosen.restaurant.cuisine
        category_counts[cuisine] = category_counts.get(cuisine, 0) + 1
        remaining.remove(best_idx)

    return selected
