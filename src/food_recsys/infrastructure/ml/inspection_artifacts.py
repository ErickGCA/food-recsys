"""Persistence and offline A/B analysis for Learning Lab inspection artifacts.

Handles:
1. Phase 2 — Training Time Machine (`training_snapshots.json`)
2. Phase 3 — LogQ Popularity Bias A/B Comparison (`logq_comparison.json`)
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from food_recsys.domain.entities import DatasetBundle, Interaction, Restaurant, User
from food_recsys.infrastructure.ml.metrics import evaluate_retrieval
from food_recsys.infrastructure.ml.preprocessing import (
    FeatureEncoder,
    build_leak_free_profiles,
    temporal_three_way_split,
)
from food_recsys.infrastructure.ml.trainer import (
    EpochPoint,
    EpochSnapshot,
    TrainingConfig,
    TrainingResult,
    TwoTowerTrainer,
)
from food_recsys.infrastructure.ml.two_tower import TwoTowerModel


@dataclass(frozen=True)
class TopRecommendedItem:
    """Most frequently recommended item across validation queries."""

    restaurant_id: str
    name: str
    cuisine: str
    recommended_pct: float


@dataclass(frozen=True)
class LogQVariantReport:
    """Offline retrieval quality and popularity-bias diagnostics for one model variant."""

    use_logq: bool
    recall_at_k: float
    ndcg_at_k: float
    catalog_coverage: float
    avg_recommended_popularity: float
    top_items: list[TopRecommendedItem]


@dataclass(frozen=True)
class LogQComparisonReport:
    """Side-by-side comparison of Two-Tower trained WITH vs. WITHOUT LogQ correction."""

    k: int
    with_logq: LogQVariantReport
    without_logq: LogQVariantReport
    delta_recall_at_k: float
    delta_ndcg_at_k: float
    delta_coverage: float


def save_epoch_snapshots(snapshots: list[EpochSnapshot], path: Path) -> None:
    """Serialize epoch snapshots to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(s) for s in snapshots]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_epoch_snapshots(path: Path) -> list[EpochSnapshot]:
    """Load persisted epoch snapshots from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EpochSnapshot(
            epoch=int(item["epoch"]),
            train_loss=float(item["train_loss"]),
            recall_at_k=float(item["recall_at_k"]),
            ndcg_at_k=float(item["ndcg_at_k"]),
            points=[
                EpochPoint(
                    restaurant_id=str(p["restaurant_id"]),
                    name=str(p["name"]),
                    cuisine=str(p["cuisine"]),
                    x=float(p["x"]),
                    y=float(p["y"]),
                )
                for p in item["points"]
            ],
        )
        for item in raw
    ]


def _evaluate_variant_bias(
    model: TwoTowerModel,
    encoder: FeatureEncoder,
    restaurants: list[Restaurant],
    users_by_id: dict[str, User],
    restaurants_by_id: dict[str, Restaurant],
    train_interactions: list[Interaction],
    val_interactions: list[Interaction],
    k: int,
    use_logq: bool,
) -> LogQVariantReport:
    """Measure Recall@K, NDCG@K, catalog coverage, and popularity concentration."""
    model.eval()
    catalog_ids = [r.restaurant_id for r in restaurants]

    train_counts = Counter(inter.restaurant_id for inter in train_interactions)
    max_pop = max(train_counts.values(), default=1)
    pop_norm = {rid: train_counts.get(rid, 0) / max_pop for rid in catalog_ids}

    recommended_counts: Counter[str] = Counter()
    pop_scores: list[float] = []

    with torch.no_grad():
        enc_items = [encoder.encode_restaurant(r) for r in restaurants]
        item_vecs = model.encode_item(
            torch.tensor([e.restaurant_idx for e in enc_items], dtype=torch.long),
            torch.tensor([e.cuisine_idx for e in enc_items], dtype=torch.long),
            torch.tensor([e.continuous for e in enc_items], dtype=torch.float32),
        )  # (N_items, D)

        def recommend_stage1(inter: Interaction, top_k: int) -> list[str]:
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
            top_indices = torch.topk(scores, k=min(top_k, len(catalog_ids))).indices.tolist()
            rec_ids = [catalog_ids[i] for i in top_indices]
            for rid in rec_ids:
                recommended_counts[rid] += 1
                pop_scores.append(pop_norm.get(rid, 0.0))
            return rec_ids

        metrics = evaluate_retrieval(recommend_stage1, val_interactions, k=k)

    num_queries = max(len(val_interactions), 1)
    coverage = len(recommended_counts) / max(len(catalog_ids), 1)
    avg_pop = sum(pop_scores) / max(len(pop_scores), 1)

    top_items = [
        TopRecommendedItem(
            restaurant_id=rid,
            name=restaurants_by_id[rid].name,
            cuisine=restaurants_by_id[rid].cuisine,
            recommended_pct=round((cnt / num_queries) * 100.0, 1),
        )
        for rid, cnt in recommended_counts.most_common(5)
    ]

    return LogQVariantReport(
        use_logq=use_logq,
        recall_at_k=round(metrics.recall_at_k, 4),
        ndcg_at_k=round(metrics.ndcg_at_k, 4),
        catalog_coverage=round(coverage, 4),
        avg_recommended_popularity=round(avg_pop, 4),
        top_items=top_items,
    )


def run_logq_ab_comparison(
    bundle: DatasetBundle,
    config: TrainingConfig,
    precomputed_with_logq: TrainingResult | None = None,
) -> LogQComparisonReport:
    """Compare Two-Tower trained WITH vs. WITHOUT LogQ popularity bias correction."""
    stage1_train, _stage2_train, test_interactions = temporal_three_way_split(
        bundle.interactions,
        ranker_ratio=config.ranker_val_ratio,
        test_ratio=config.val_ratio,
    )
    if config.recompute_profiles_from_train:
        users, restaurants = build_leak_free_profiles(
            bundle.users, bundle.restaurants, stage1_train
        )
    else:
        users, restaurants = list(bundle.users), list(bundle.restaurants)

    users_by_id = {u.user_id: u for u in users}
    restaurants_by_id = {r.restaurant_id: r for r in restaurants}

    if precomputed_with_logq is not None:
        with_res = precomputed_with_logq
    else:
        with_cfg = replace(config, use_logq_correction=True, capture_snapshots=False)
        with_res = TwoTowerTrainer(with_cfg).train(bundle)

    without_cfg = replace(config, use_logq_correction=False, capture_snapshots=False)
    without_res = TwoTowerTrainer(without_cfg).train(bundle)

    with_report = _evaluate_variant_bias(
        model=with_res.model,
        encoder=with_res.encoder,
        restaurants=restaurants,
        users_by_id=users_by_id,
        restaurants_by_id=restaurants_by_id,
        train_interactions=stage1_train,
        val_interactions=test_interactions,
        k=config.eval_k,
        use_logq=True,
    )
    without_report = _evaluate_variant_bias(
        model=without_res.model,
        encoder=without_res.encoder,
        restaurants=restaurants,
        users_by_id=users_by_id,
        restaurants_by_id=restaurants_by_id,
        train_interactions=stage1_train,
        val_interactions=test_interactions,
        k=config.eval_k,
        use_logq=False,
    )

    return LogQComparisonReport(
        k=config.eval_k,
        with_logq=with_report,
        without_logq=without_report,
        delta_recall_at_k=round(with_report.recall_at_k - without_report.recall_at_k, 4),
        delta_ndcg_at_k=round(with_report.ndcg_at_k - without_report.ndcg_at_k, 4),
        delta_coverage=round(with_report.catalog_coverage - without_report.catalog_coverage, 4),
    )


def save_logq_comparison(report: LogQComparisonReport, path: Path) -> None:
    """Serialize LogQ A/B comparison report to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def load_logq_comparison(path: Path) -> LogQComparisonReport:
    """Load persisted LogQ A/B comparison report from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))

    def _parse_variant(v: dict[str, object]) -> LogQVariantReport:
        raw_items = v["top_items"]
        assert isinstance(raw_items, list)
        items = [
            TopRecommendedItem(
                restaurant_id=str(i["restaurant_id"]),
                name=str(i["name"]),
                cuisine=str(i["cuisine"]),
                recommended_pct=float(i["recommended_pct"]),
            )
            for i in raw_items
        ]
        return LogQVariantReport(
            use_logq=bool(v["use_logq"]),
            recall_at_k=float(str(v["recall_at_k"])),
            ndcg_at_k=float(str(v["ndcg_at_k"])),
            catalog_coverage=float(str(v["catalog_coverage"])),
            avg_recommended_popularity=float(str(v["avg_recommended_popularity"])),
            top_items=items,
        )

    return LogQComparisonReport(
        k=int(raw["k"]),
        with_logq=_parse_variant(raw["with_logq"]),
        without_logq=_parse_variant(raw["without_logq"]),
        delta_recall_at_k=float(raw["delta_recall_at_k"]),
        delta_ndcg_at_k=float(raw["delta_ndcg_at_k"]),
        delta_coverage=float(raw["delta_coverage"]),
    )
