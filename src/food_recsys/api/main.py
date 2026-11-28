"""Uvicorn entrypoint for running the Food RecSys API and visual demo.

Run via:
    uv run uvicorn food_recsys.api.main:app --reload

Loads trained artifacts from `artifacts/` (or trains automatically on first boot).
Uses in-memory storage by default for zero-friction local demos; set
`USE_EXTERNAL_INFRA=1` after `docker compose up -d` to connect to PostgreSQL + Redis.
"""

import os
from dataclasses import dataclass

import numpy as np
import torch

from food_recsys.api.app import create_app
from food_recsys.api.schemas import EmbeddingPointDTO, UserSummaryDTO
from food_recsys.application.order_service import OrderService
from food_recsys.application.recommend_service import RecommendService
from food_recsys.domain.entities import Restaurant
from food_recsys.infrastructure.config import AppSettings
from food_recsys.infrastructure.data.instacart_adapter import (
    InstacartConfig,
    InstacartDatasetAdapter,
)
from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)
from food_recsys.infrastructure.ml.preprocessing import FeatureEncoder
from food_recsys.infrastructure.ml.query_encoder import PyTorchUserQueryEncoder
from food_recsys.infrastructure.ml.ranker import CrossFeatureRanker
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TwoTowerTrainer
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


def project_embeddings_pca_2d(
    restaurants: list[Restaurant],
    vectors: list[list[float]],
) -> list[EmbeddingPointDTO]:
    """Project D-dimensional restaurant embeddings to 2D via NumPy SVD (PCA)."""
    if len(vectors) < 2:
        return []
    matrix = np.asarray(vectors, dtype=np.float32)  # (N, D)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T  # (N, 2)
    return [
        EmbeddingPointDTO(
            restaurant_id=rest.restaurant_id,
            name=rest.name,
            cuisine=rest.cuisine,
            x=round(float(coords[i, 0]), 4),
            y=round(float(coords[i, 1]), 4),
        )
        for i, rest in enumerate(restaurants)
    ]


@dataclass
class _RuntimeContainer:
    service: RecommendService
    order_service: OrderService
    sample_users: list[UserSummaryDTO]
    embeddings_2d: list[EmbeddingPointDTO]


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

    ranker: CrossFeatureRanker | None = None
    if model_path.exists() and encoder_path.exists():
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model_cfg: TwoTowerConfig = checkpoint["config"]
        model = TwoTowerModel(model_cfg)
        model.load_state_dict(checkpoint["state_dict"])
        encoder = FeatureEncoder.load(encoder_path)
        if ranker_path.exists():
            ranker = CrossFeatureRanker.load(ranker_path)
    else:
        trained = TwoTowerTrainer(TrainingConfig(seed=settings.random_seed)).train(bundle)
        model = trained.model
        encoder = trained.encoder
        ranker = trained.ranker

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
    )
    order_service = OrderService(
        order_repo=order_repo,
        user_repo=user_repo,
        restaurant_repo=rest_repo,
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
    embeddings_2d = project_embeddings_pca_2d(bundle.restaurants, item_vectors)
    return _RuntimeContainer(
        service=service,
        order_service=order_service,
        sample_users=sample_users,
        embeddings_2d=embeddings_2d,
    )


_container: _RuntimeContainer | None = None


def _get_container() -> _RuntimeContainer:
    global _container
    if _container is None:
        _container = _bootstrap_runtime()
    return _container


app = create_app(
    service_provider=lambda: _get_container().service,
    users_provider=lambda: _get_container().sample_users,
    embeddings_provider=lambda: _get_container().embeddings_2d,
    order_service_provider=lambda: _get_container().order_service,
)
