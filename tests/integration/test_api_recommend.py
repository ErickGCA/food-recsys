"""End-to-end integration tests for the FastAPI serving layer."""

from fastapi.testclient import TestClient

from food_recsys.api.app import create_app
from food_recsys.api.main import _to_epoch_dtos, _to_logq_dto
from food_recsys.application.order_service import OrderService
from food_recsys.application.recommend_service import RecommendService
from food_recsys.infrastructure.data.mock_food_dataset import (
    MockDatasetConfig,
    MockFoodDataset,
)
from food_recsys.infrastructure.ml.inspection_artifacts import run_logq_ab_comparison
from food_recsys.infrastructure.ml.query_encoder import PyTorchUserQueryEncoder
from food_recsys.infrastructure.ml.trainer import TrainingConfig, TwoTowerTrainer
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


class _FakeRedis:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self._data[name] = value
        return True

    def get(self, name: str) -> str | None:
        return self._data.get(name)

    def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self._data:
                del self._data[name]
                removed += 1
        return removed


def _build_test_client() -> TestClient:
    bundle = MockFoodDataset(
        MockDatasetConfig(num_users=30, num_restaurants=20, num_interactions=300, seed=42)
    ).load()
    train_cfg = TrainingConfig(epochs=3, batch_size=64, embedding_dim=16, hidden_dim=32, seed=42)
    trained = TwoTowerTrainer(train_cfg).train(bundle)
    logq_report = run_logq_ab_comparison(bundle, train_cfg, precomputed_with_logq=trained)

    engine = create_db_engine("sqlite:///:memory:")
    init_schema(engine)
    user_repo = PostgresUserRepository(engine)
    rest_repo = PostgresRestaurantRepository(engine)
    order_repo = PostgresOrderRepository(engine)
    user_repo.upsert_many(bundle.users)
    rest_repo.upsert_many(bundle.restaurants)

    query_encoder = PyTorchUserQueryEncoder(trained.model, trained.encoder)
    item_ids, item_vecs = query_encoder.encode_catalog(bundle.restaurants)
    faiss_index = FaissVectorIndex(dimension=16)
    faiss_index.add(item_ids, item_vecs)

    feature_store = RedisFeatureStore(client=_FakeRedis())
    service = RecommendService(
        user_repo=user_repo,
        restaurant_repo=rest_repo,
        feature_store=feature_store,
        query_encoder=query_encoder,
        vector_index=faiss_index,
        ranker=trained.ranker,
    )
    order_service = OrderService(
        order_repo=order_repo,
        feature_store=feature_store,
    )
    return TestClient(
        create_app(
            service_provider=lambda: service,
            order_service_provider=lambda: order_service,
            feature_store_provider=lambda: feature_store,
            feature_explainer=trained.ranker.explain_candidate,
            epochs_provider=lambda: _to_epoch_dtos(trained.epoch_snapshots),
            logq_ab_provider=lambda: _to_logq_dto(logq_report),
        )
    )


class TestFastApiEndpoints:
    def test_health_and_demo_ui_endpoints(self) -> None:
        client = _build_test_client()
        assert client.get("/health").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}

        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Food RecSys" in ui_resp.text
        assert client.get("/users").status_code == 200
        assert client.get("/embeddings").status_code == 200

    def test_recommend_returns_ranked_restaurants_and_handles_cold_start(self) -> None:
        client = _build_test_client()

        # Known user
        response = client.post(
            "/recommend",
            json={"user_id": "u_0001", "hour_of_day": 20, "day_of_week": 4, "top_k": 5},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["user_id"] == "u_0001"
        assert len(body["recommendations"]) == 5
        scores = [item["score"] for item in body["recommendations"]]
        assert scores == sorted(scores, reverse=True)
        assert body["timings_ms"]["total_ms"] >= 0.0
        assert body["timings_ms"]["ranking_ms"] >= 0.0

        # Cold-start user
        cold_resp = client.post(
            "/recommend",
            json={"user_id": "u_cold_start", "hour_of_day": 8, "day_of_week": 1, "top_k": 3},
        )
        assert cold_resp.status_code == 200
        assert len(cold_resp.json()["recommendations"]) == 3

    def test_recommend_rejects_invalid_hour_with_422(self) -> None:
        client = _build_test_client()
        response = client.post(
            "/recommend",
            json={"user_id": "u_0001", "hour_of_day": 25, "day_of_week": 4, "top_k": 5},
        )
        assert response.status_code == 422

    def test_create_order_updates_user_profile_and_rejects_unknown_restaurant(self) -> None:
        client = _build_test_client()

        # Missing Idempotency-Key -> 400
        no_key = client.post(
            "/orders",
            json={"user_id": "u_new_buyer", "restaurant_id": "r_0000", "order_value": 50},
        )
        assert no_key.status_code == 400

        # Unknown restaurant -> 404
        missing = client.post(
            "/orders",
            headers={"Idempotency-Key": "idem-missing-1"},
            json={"user_id": "u_new_buyer", "restaurant_id": "r_does_not_exist", "order_value": 50},
        )
        assert missing.status_code == 404

        # Valid order -> 201 and creates/refreshes user profile live
        created = client.post(
            "/orders",
            headers={"Idempotency-Key": "idem-valid-1"},
            json={"user_id": "u_new_buyer", "restaurant_id": "r_0000", "order_value": 80.0},
        )
        assert created.status_code == 201
        body = created.json()
        assert body["order"]["user_id"] == "u_new_buyer"
        assert body["order"]["restaurant_id"] == "r_0000"
        assert body["updated_user"]["avg_ticket"] == 80.0
        assert body["idempotent_replay"] is False

        # Subsequent recommend works seamlessly with refreshed Redis profile
        rec_resp = client.post(
            "/recommend",
            json={"user_id": "u_new_buyer", "hour_of_day": 20, "day_of_week": 4, "top_k": 3},
        )
        assert rec_resp.status_code == 200

    def test_inspect_funnel_returns_stage1_stage2_deltas_and_features(self) -> None:
        client = _build_test_client()
        resp = client.post(
            "/inspect/funnel",
            json={"user_id": "u_0001", "hour_of_day": 20, "day_of_week": 4, "top_k": 5},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["stage1_candidates"]) == 5
        assert len(body["stage2_ranked"]) == 5
        first = body["stage2_ranked"][0]
        assert first["stage2_rank"] == 1
        assert "retrieval_score" in first["features"]
        assert "user_item_affinity" in first["features"]
        assert body["timings_ms"]["total_ms"] >= 0.0

    def test_recommend_supports_mmr_diversity_and_category_cap(self) -> None:
        client = _build_test_client()
        resp = client.post(
            "/recommend",
            json={
                "user_id": "u_0001",
                "hour_of_day": 20,
                "day_of_week": 4,
                "top_k": 4,
                "diversity_lambda": 0.8,
                "max_per_category": 1,
            },
        )
        assert resp.status_code == 200
        recs = resp.json()["recommendations"]
        assert len(recs) == 4
        cuisines = [item["restaurant"]["cuisine"] for item in recs]
        assert len(cuisines) == len(set(cuisines))

    def test_cache_eviction_toggles_redis_hit_and_miss(self) -> None:
        client = _build_test_client()

        # First lookup misses Redis (populates cache from DB)
        first = client.post(
            "/inspect/funnel",
            json={"user_id": "u_0001", "hour_of_day": 20, "day_of_week": 4, "top_k": 3},
        )
        assert first.status_code == 200
        assert first.json()["timings_ms"]["cache_hit"] is False

        # Second lookup hits Redis
        second = client.post(
            "/inspect/funnel",
            json={"user_id": "u_0001", "hour_of_day": 20, "day_of_week": 4, "top_k": 3},
        )
        assert second.status_code == 200
        assert second.json()["timings_ms"]["cache_hit"] is True

        # Evict cache -> returns evicted=True, next lookup misses again
        evict = client.delete("/cache/users/u_0001")
        assert evict.status_code == 200
        assert evict.json() == {"user_id": "u_0001", "evicted": True}

        third = client.post(
            "/inspect/funnel",
            json={"user_id": "u_0001", "hour_of_day": 20, "day_of_week": 4, "top_k": 3},
        )
        assert third.status_code == 200
        assert third.json()["timings_ms"]["cache_hit"] is False

    def test_inspect_epochs_and_logq_ab_endpoints(self) -> None:
        client = _build_test_client()

        epochs_resp = client.get("/inspect/epochs")
        assert epochs_resp.status_code == 200
        epochs_body = epochs_resp.json()
        assert len(epochs_body["epochs"]) >= 2
        assert epochs_body["epochs"][0]["epoch"] == 0

        ab_resp = client.get("/inspect/logq-ab")
        assert ab_resp.status_code == 200
        ab_body = ab_resp.json()
        assert ab_body["with_logq"]["use_logq"] is True
        assert ab_body["without_logq"]["use_logq"] is False

    def test_cors_preflight_allows_local_frontend_origin(self) -> None:
        client = _build_test_client()
        resp = client.options(
            "/inspect/funnel",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type,X-API-Key",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
