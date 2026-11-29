"""Uvicorn entrypoint for running the Food RecSys API and visual demo.

Run via:
    uv run uvicorn food_recsys.api.main:app --reload

Loads trained artifacts from `artifacts/` (or trains automatically on first boot).
Uses in-memory storage by default for zero-friction local demos; set
`USE_EXTERNAL_INFRA=1` after `docker compose up -d` to connect to PostgreSQL + Redis.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from food_recsys.api.app import create_app
from food_recsys.api.schemas import (
    EmbeddingPointDTO,
    EpochSnapshotDTO,
    LogQComparisonResponse,
    LogQVariantDTO,
    TopRecommendedItemDTO,
    UserSummaryDTO,
)
from food_recsys.application.order_service import OrderService
from food_recsys.application.recommend_service import RecommendService
from food_recsys.domain.entities import Restaurant, User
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
    LogQComparisonReport,
    load_epoch_snapshots,
    load_logq_comparison,
    run_logq_ab_comparison,
)
from food_recsys.infrastructure.ml.preprocessing import FeatureEncoder
from food_recsys.infrastructure.ml.query_encoder import PyTorchUserQueryEncoder
from food_recsys.infrastructure.ml.ranker import CrossFeatureRanker
from food_recsys.infrastructure.ml.trainer import EpochSnapshot, TrainingConfig, TwoTowerTrainer
from food_recsys.infrastructure.ml.two_tower import TwoTowerConfig, TwoTowerModel
from food_recsys.infrastructure.storage.postgres_models import (
    create_db_engine,
    init_schema,
)
from food_recsys.infrastructure.storage.postgres_repositories import (
    PostgresOrderRepository,
    PostgresRestaurantRepository,
    PostgresUserRepository,
)
from food_recsys.infrastructure.storage.redis_feature_store import RedisFeatureStore
from food_recsys.infrastructure.storage.redis_streams import RedisStreamOrderBroker
from food_recsys.infrastructure.vector_db.faiss_index import FaissVectorIndex


class _LocalDictRedis:
    """In-memory Redis fallback when running without Docker."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self._data[name] = value
        return True

    def get(self, name: str) -> str | None:
        return self._data.get(name)

    def mget(self, keys: Sequence[str]) -> list[str | None]:
        return [self._data.get(k) for k in keys]

    def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self._data:
                del self._data[name]
                removed += 1
        return removed


@dataclass
class _PcaProjector:
    """Projects D-dimensional embeddings into the fitted 2D PCA basis."""

    mean: NDArray[np.float32]
    components: NDArray[np.float32]  # (2, D)

    def transform_one(self, vector: list[float]) -> tuple[float, float]:
        vec = np.asarray(vector, dtype=np.float32)  # (D,)
        coords = (vec - self.mean) @ self.components.T  # (2,)
        return (round(float(coords[0]), 4), round(float(coords[1]), 4))


def fit_pca_2d(
    restaurants: list[Restaurant],
    vectors: list[list[float]],
) -> tuple[list[EmbeddingPointDTO], _PcaProjector | None]:
    """Fit 2D PCA via NumPy SVD on catalog embeddings and return points + projector."""
    if len(vectors) < 2:
        return [], None
    matrix = np.asarray(vectors, dtype=np.float32)  # (N, D)
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]  # (2, D)
    coords = centered @ components.T  # (N, 2)
    points = [
        EmbeddingPointDTO(
            restaurant_id=rest.restaurant_id,
            name=rest.name,
            cuisine=rest.cuisine,
            x=round(float(coords[i, 0]), 4),
            y=round(float(coords[i, 1]), 4),
        )
        for i, rest in enumerate(restaurants)
    ]
    return points, _PcaProjector(mean=mean, components=components)


@dataclass
class _RuntimeContainer:
    service: RecommendService
    order_service: OrderService
    query_encoder: PyTorchUserQueryEncoder
    ranker: CrossFeatureRanker | None
    user_repo: PostgresUserRepository
    feature_store: RedisFeatureStore
    pca: _PcaProjector | None
    sample_users: list[UserSummaryDTO]
    embeddings_2d: list[EmbeddingPointDTO]
    epoch_snapshots: list[EpochSnapshotDTO]
    logq_ab: LogQComparisonResponse | None

    def project_user(self, user_id: str, hour_of_day: int, day_of_week: int) -> tuple[float, float]:
        if self.pca is None:
            return (0.0, 0.0)
        from food_recsys.domain.entities import User

        user = (
            self.feature_store.get_user_features(user_id)
            or self.user_repo.get_by_id(user_id)
            or User(user_id=user_id, avg_ticket=50.0, preferred_cuisine="unknown")
        )
        vec = self.query_encoder.encode_user_vector(user, hour_of_day, day_of_week)
        return self.pca.transform_one(vec)

    def list_live_sample_users(self) -> list[UserSummaryDTO]:
        """Return sample users hydrated with the latest Redis/PostgreSQL features."""
        user_ids = [u.user_id for u in self.sample_users]
        cached = self.feature_store.get_many_user_features(user_ids)
        missing_ids = [uid for uid in user_ids if uid not in cached]
        persisted = (
            {u.user_id: u for u in self.user_repo.get_by_ids(missing_ids)} if missing_ids else {}
        )

        live: list[UserSummaryDTO] = []
        for fallback in self.sample_users:
            user = cached.get(fallback.user_id) or persisted.get(fallback.user_id)
            if user is not None:
                live.append(
                    UserSummaryDTO(
                        user_id=user.user_id,
                        avg_ticket=user.avg_ticket,
                        preferred_cuisine=user.preferred_cuisine,
                    )
                )
            else:
                live.append(fallback)
        return live


def _to_epoch_dtos(snapshots: list[EpochSnapshot]) -> list[EpochSnapshotDTO]:
    return [
        EpochSnapshotDTO(
            epoch=s.epoch,
            train_loss=s.train_loss,
            recall_at_k=s.recall_at_k,
            ndcg_at_k=s.ndcg_at_k,
            points=[
                EmbeddingPointDTO(
                    restaurant_id=p.restaurant_id,
                    name=p.name,
                    cuisine=p.cuisine,
                    x=p.x,
                    y=p.y,
                )
                for p in s.points
            ],
        )
        for s in snapshots
    ]


def _to_logq_dto(report: LogQComparisonReport) -> LogQComparisonResponse:
    def _variant(v: object) -> LogQVariantDTO:
        from food_recsys.infrastructure.ml.inspection_artifacts import LogQVariantReport

        assert isinstance(v, LogQVariantReport)
        return LogQVariantDTO(
            use_logq=v.use_logq,
            recall_at_k=v.recall_at_k,
            ndcg_at_k=v.ndcg_at_k,
            catalog_coverage=v.catalog_coverage,
            avg_recommended_popularity=v.avg_recommended_popularity,
            top_items=[
                TopRecommendedItemDTO(
                    restaurant_id=i.restaurant_id,
                    name=i.name,
                    cuisine=i.cuisine,
                    recommended_pct=i.recommended_pct,
                )
                for i in v.top_items
            ],
        )

    return LogQComparisonResponse(
        k=report.k,
        with_logq=_variant(report.with_logq),
        without_logq=_variant(report.without_logq),
        delta_recall_at_k=report.delta_recall_at_k,
        delta_ndcg_at_k=report.delta_ndcg_at_k,
        delta_coverage=report.delta_coverage,
    )


def _bootstrap_runtime() -> _RuntimeContainer:
    settings = AppSettings()
    dataset_name = os.getenv("DATASET_SOURCE", "mock").lower()
    if dataset_name == "instacart":
        bundle = InstacartDatasetAdapter(
            InstacartConfig(raw_dir=settings.data_dir / "raw" / "instacart")
        ).load()
    else:
        bundle = MockFoodDataset(MockDatasetConfig(seed=settings.random_seed)).load()

    model_path = settings.artifacts_dir / "two_tower.pt"
    encoder_path = settings.artifacts_dir / "encoder.json"
    ranker_path = settings.artifacts_dir / "ranker.pt"
    snapshots_path = settings.artifacts_dir / "training_snapshots.json"
    logq_path = settings.artifacts_dir / "logq_comparison.json"

    ranker: CrossFeatureRanker | None = None
    epoch_snapshots_dto: list[EpochSnapshotDTO] = []
    logq_ab_dto: LogQComparisonResponse | None = None

    if model_path.exists() and encoder_path.exists():
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model_cfg: TwoTowerConfig = checkpoint["config"]
        model = TwoTowerModel(model_cfg)
        model.load_state_dict(checkpoint["state_dict"])
        encoder = FeatureEncoder.load(encoder_path)
        if ranker_path.exists():
            ranker = CrossFeatureRanker.load(ranker_path)
        if snapshots_path.exists():
            epoch_snapshots_dto = _to_epoch_dtos(load_epoch_snapshots(snapshots_path))
        if logq_path.exists():
            logq_ab_dto = _to_logq_dto(load_logq_comparison(logq_path))
    else:
        train_cfg = TrainingConfig(seed=settings.random_seed)
        trained = TwoTowerTrainer(train_cfg).train(bundle)
        model = trained.model
        encoder = trained.encoder
        ranker = trained.ranker
        epoch_snapshots_dto = _to_epoch_dtos(trained.epoch_snapshots)
        logq_ab_dto = _to_logq_dto(
            run_logq_ab_comparison(bundle, train_cfg, precomputed_with_logq=trained)
        )

    query_encoder = PyTorchUserQueryEncoder(model, encoder)
    item_ids, item_vectors = query_encoder.encode_catalog(bundle.restaurants)
    faiss_index = FaissVectorIndex(dimension=model.config.embedding_dim)
    faiss_index.add(item_ids, item_vectors)

    use_external = os.getenv("USE_EXTERNAL_INFRA", "0") == "1"
    db_url = settings.database_url if use_external else "sqlite:///:memory:"
    engine = create_db_engine(db_url)
    init_schema(engine)

    user_repo = PostgresUserRepository(engine)
    rest_repo = PostgresRestaurantRepository(engine)
    order_repo = PostgresOrderRepository(engine)
    if not use_external:
        user_repo.upsert_many(bundle.users)
        rest_repo.upsert_many(bundle.restaurants)

    if use_external:
        feature_store = RedisFeatureStore.from_url(
            settings.redis_url, ttl_seconds=settings.feature_ttl_seconds
        )
    else:
        feature_store = RedisFeatureStore(client=_LocalDictRedis())

    service = RecommendService(
        user_repo=user_repo,
        restaurant_repo=rest_repo,
        feature_store=feature_store,
        query_encoder=query_encoder,
        vector_index=faiss_index,
        ranker=ranker,
        order_repo=order_repo,
    )
    order_service = OrderService(
        order_repo=order_repo,
        feature_store=feature_store,
    )
    sample_users = [
        UserSummaryDTO(
            user_id=u.user_id,
            avg_ticket=u.avg_ticket,
            preferred_cuisine=u.preferred_cuisine,
        )
        for u in bundle.users[:25]
    ]
    embeddings_2d, pca = fit_pca_2d(bundle.restaurants, item_vectors)
    return _RuntimeContainer(
        service=service,
        order_service=order_service,
        query_encoder=query_encoder,
        ranker=ranker,
        user_repo=user_repo,
        feature_store=feature_store,
        pca=pca,
        sample_users=sample_users,
        embeddings_2d=embeddings_2d,
        epoch_snapshots=epoch_snapshots_dto,
        logq_ab=logq_ab_dto,
    )


_container: _RuntimeContainer | None = None


def _get_container() -> _RuntimeContainer:
    global _container
    if _container is None:
        _container = _bootstrap_runtime()
    return _container


_settings = AppSettings()
_stream_broker: RedisStreamOrderBroker | None = None


def _get_stream_broker() -> RedisStreamOrderBroker:
    global _stream_broker
    if _stream_broker is None:
        _stream_broker = RedisStreamOrderBroker.from_url(_settings.redis_url)
    return _stream_broker


def _explain_candidate(user: User, restaurant: Restaurant, score: float) -> dict[str, float]:
    ranker = _get_container().ranker
    if ranker is None:
        return {}
    return ranker.explain_candidate(user, restaurant, score)


app = create_app(
    service_provider=lambda: _get_container().service,
    users_provider=lambda: _get_container().list_live_sample_users(),
    embeddings_provider=lambda: _get_container().embeddings_2d,
    order_service_provider=lambda: _get_container().order_service,
    user_point_provider=lambda uid, h, d: _get_container().project_user(uid, h, d),
    event_publisher_provider=_get_stream_broker,
    feature_store_provider=lambda: _get_container().feature_store,
    feature_explainer=_explain_candidate,
    epochs_provider=lambda: _get_container().epoch_snapshots,
    logq_ab_provider=lambda: _get_container().logq_ab,
    api_key=_settings.api_key,
    rate_limit_per_minute=_settings.rate_limit_per_minute,
    cors_origins=[o.strip() for o in _settings.cors_origins.split(",") if o.strip()],
)
