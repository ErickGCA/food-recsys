"""FastAPI application factory with observability, security, and hardened ingestion."""

import hmac
from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from food_recsys.api.schemas import (
    AsyncOrderAcceptedResponse,
    BatchOrderRequest,
    BatchOrderResponse,
    CacheEvictResponse,
    CreateOrderRequest,
    CreateOrderResponse,
    EmbeddingPointDTO,
    EpochSnapshotDTO,
    FunnelInspectResponse,
    HealthResponse,
    LogQComparisonResponse,
    OrderDTO,
    RankedItemInspectionDTO,
    RecommendationItemDTO,
    RecommendRequest,
    RecommendResponse,
    RestaurantDTO,
    StageTimingsDTO,
    TrainingEpochsResponse,
    UserSummaryDTO,
)
from food_recsys.api.security import (
    InMemoryRateLimiter,
    RateLimitMiddleware,
    RequestContextMiddleware,
)
from food_recsys.application.order_service import OrderService, RestaurantNotFoundError
from food_recsys.application.recommend_service import RecommendService
from food_recsys.domain.entities import Restaurant, User
from food_recsys.domain.ports import FeatureStore, OrderEventPublisher
from food_recsys.infrastructure.observability import (
    ORDERS_INGESTED_TOTAL,
    STAGE_LATENCY_MS,
    configure_structured_logging,
    request_id_ctx,
)

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def create_app(
    service_provider: Callable[[], RecommendService],
    users_provider: Callable[[], list[UserSummaryDTO]] | None = None,
    embeddings_provider: Callable[[], list[EmbeddingPointDTO]] | None = None,
    order_service_provider: Callable[[], OrderService] | None = None,
    user_point_provider: Callable[[str, int, int], tuple[float, float]] | None = None,
    event_publisher_provider: Callable[[], OrderEventPublisher] | None = None,
    feature_store_provider: Callable[[], FeatureStore] | None = None,
    feature_explainer: Callable[[User, Restaurant, float], dict[str, float]] | None = None,
    epochs_provider: Callable[[], list[EpochSnapshotDTO]] | None = None,
    logq_ab_provider: Callable[[], LogQComparisonResponse | None] | None = None,
    api_key: str | None = None,
    rate_limit_per_minute: int = 120,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build a hardened FastAPI application with DI, security, and observability."""
    configure_structured_logging()
    app = FastAPI(
        title="Food RecSys API",
        version="0.2.0",
        description="Two-Tower + FAISS + Stage-2 Ranking food delivery recommendation API.",
    )

    app.add_middleware(
        RateLimitMiddleware,
        limiter=InMemoryRateLimiter(max_requests=rate_limit_per_minute, window_seconds=60),
    )
    app.add_middleware(RequestContextMiddleware)
    allowed_origins = (
        cors_origins
        if cors_origins is not None
        else ["http://localhost:5173", "http://localhost:3000"]
    )
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error_code": "internal_server_error",
                "message": "An unexpected internal error occurred.",
                "request_id": request_id_ctx.get(),
            },
        )

    def get_recommend_service() -> RecommendService:
        return service_provider()

    def verify_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        if not api_key:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo_ui() -> HTMLResponse:
        return HTMLResponse(content=_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/metrics", tags=["system"], include_in_schema=True)
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/users", response_model=list[UserSummaryDTO], tags=["demo"])
    def list_sample_users() -> list[UserSummaryDTO]:
        if users_provider is None:
            return []
        return users_provider()

    @app.get("/embeddings", response_model=list[EmbeddingPointDTO], tags=["demo"])
    def list_embeddings_2d() -> list[EmbeddingPointDTO]:
        if embeddings_provider is None:
            return []
        return embeddings_provider()

    @app.post("/recommend", response_model=RecommendResponse, tags=["recommendations"])
    def recommend(
        payload: RecommendRequest,
        service: RecommendService = Depends(get_recommend_service),
    ) -> RecommendResponse:
        recs, timings = service.recommend_with_timings(
            user_id=payload.user_id,
            hour_of_day=payload.hour_of_day,
            day_of_week=payload.day_of_week,
            top_k=payload.top_k,
            diversity_lambda=payload.diversity_lambda,
            max_per_category=payload.max_per_category,
        )
        STAGE_LATENCY_MS.labels(stage="redis").observe(timings.user_lookup_ms)
        STAGE_LATENCY_MS.labels(stage="user_tower").observe(timings.user_tower_ms)
        STAGE_LATENCY_MS.labels(stage="faiss").observe(timings.faiss_search_ms)
        STAGE_LATENCY_MS.labels(stage="postgres").observe(timings.enrichment_ms)
        STAGE_LATENCY_MS.labels(stage="ranker").observe(timings.ranking_ms)

        items = [
            RecommendationItemDTO(
                restaurant=RestaurantDTO(
                    restaurant_id=rec.restaurant.restaurant_id,
                    name=rec.restaurant.name,
                    cuisine=rec.restaurant.cuisine,
                    price_tier=rec.restaurant.price_tier,
                    rating=rec.restaurant.rating,
                    avg_delivery_min=rec.restaurant.avg_delivery_min,
                    open_hour=rec.restaurant.open_hour,
                    close_hour=rec.restaurant.close_hour,
                ),
                score=round(rec.score, 6),
            )
            for rec in recs
        ]
        user_point_2d = (
            user_point_provider(payload.user_id, payload.hour_of_day, payload.day_of_week)
            if user_point_provider is not None
            else None
        )
        return RecommendResponse(
            user_id=payload.user_id,
            hour_of_day=payload.hour_of_day,
            day_of_week=payload.day_of_week,
            recommendations=items,
            timings_ms=StageTimingsDTO(
                user_lookup_ms=timings.user_lookup_ms,
                user_tower_ms=timings.user_tower_ms,
                faiss_search_ms=timings.faiss_search_ms,
                enrichment_ms=timings.enrichment_ms,
                ranking_ms=timings.ranking_ms,
                total_ms=timings.total_ms,
                cache_hit=timings.cache_hit,
            ),
            user_point_2d=user_point_2d,
        )

    @app.post(
        "/orders",
        response_model=CreateOrderResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["orders"],
        dependencies=[Depends(verify_api_key)],
    )
    def create_order(
        payload: CreateOrderRequest,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> CreateOrderResponse:
        if not idempotency_key or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing required Idempotency-Key header.",
            )
        if order_service_provider is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OrderService is not configured.",
            )

        order_service = order_service_provider()
        try:
            result = order_service.record_order(
                user_id=payload.user_id,
                restaurant_id=payload.restaurant_id,
                order_value=payload.order_value,
                idempotency_key=idempotency_key.strip(),
            )
        except RestaurantNotFoundError as exc:
            ORDERS_INGESTED_TOTAL.labels(outcome="not_found").inc()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        if result.is_replay:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotent-Replay"] = "true"
            ORDERS_INGESTED_TOTAL.labels(outcome="replay").inc()
        else:
            ORDERS_INGESTED_TOTAL.labels(outcome="created").inc()

        return CreateOrderResponse(
            order=OrderDTO(
                order_id=result.order.order_id,
                user_id=result.order.user_id,
                restaurant_id=result.order.restaurant_id,
                order_value=result.order.order_value,
                created_at=result.order.created_at,
            ),
            updated_user=UserSummaryDTO(
                user_id=result.updated_user.user_id,
                avg_ticket=result.updated_user.avg_ticket,
                preferred_cuisine=result.updated_user.preferred_cuisine,
            ),
            idempotent_replay=result.is_replay,
        )

    @app.post(
        "/ingest/orders",
        response_model=BatchOrderResponse,
        status_code=status.HTTP_200_OK,
        tags=["ingestion"],
        dependencies=[Depends(verify_api_key)],
    )
    def ingest_orders_batch(payload: BatchOrderRequest) -> BatchOrderResponse:
        if order_service_provider is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OrderService is not configured.",
            )
        order_service = order_service_provider()
        batch_tuples = [
            (item.user_id, item.restaurant_id, item.order_value, item.idempotency_key)
            for item in payload.orders
        ]
        try:
            results = order_service.record_orders_batch(batch_tuples)
        except RestaurantNotFoundError as exc:
            ORDERS_INGESTED_TOTAL.labels(outcome="not_found").inc()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        created_count = sum(1 for r in results if not r.is_replay)
        replay_count = sum(1 for r in results if r.is_replay)
        ORDERS_INGESTED_TOTAL.labels(outcome="created").inc(created_count)
        ORDERS_INGESTED_TOTAL.labels(outcome="replay").inc(replay_count)

        dto_results = [
            CreateOrderResponse(
                order=OrderDTO(
                    order_id=r.order.order_id,
                    user_id=r.order.user_id,
                    restaurant_id=r.order.restaurant_id,
                    order_value=r.order.order_value,
                    created_at=r.order.created_at,
                ),
                updated_user=UserSummaryDTO(
                    user_id=r.updated_user.user_id,
                    avg_ticket=r.updated_user.avg_ticket,
                    preferred_cuisine=r.updated_user.preferred_cuisine,
                ),
                idempotent_replay=r.is_replay,
            )
            for r in results
        ]
        return BatchOrderResponse(
            created_count=created_count,
            replay_count=replay_count,
            results=dto_results,
        )

    @app.post(
        "/ingest/orders/async",
        response_model=AsyncOrderAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["ingestion"],
        dependencies=[Depends(verify_api_key)],
    )
    def ingest_order_async(
        payload: CreateOrderRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> AsyncOrderAcceptedResponse:
        if not idempotency_key or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing required Idempotency-Key header.",
            )
        if event_publisher_provider is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Async event publisher is not configured.",
            )
        publisher = event_publisher_provider()
        event_id = publisher.publish_order_event(
            user_id=payload.user_id,
            restaurant_id=payload.restaurant_id,
            order_value=payload.order_value,
            idempotency_key=idempotency_key.strip(),
        )
        ORDERS_INGESTED_TOTAL.labels(outcome="queued").inc()
        return AsyncOrderAcceptedResponse(
            status="accepted",
            event_id=event_id,
            idempotency_key=idempotency_key.strip(),
        )

    @app.post("/inspect/funnel", response_model=FunnelInspectResponse, tags=["inspection"])
    def inspect_funnel(
        payload: RecommendRequest,
        service: RecommendService = Depends(get_recommend_service),
    ) -> FunnelInspectResponse:
        snapshot = service.inspect_funnel(
            user_id=payload.user_id,
            hour_of_day=payload.hour_of_day,
            day_of_week=payload.day_of_week,
            top_k=payload.top_k,
            diversity_lambda=payload.diversity_lambda,
            max_per_category=payload.max_per_category,
        )
        stage1_rank_by_id = snapshot.stage1_ranks or {
            rec.restaurant.restaurant_id: (rank, rec.score)
            for rank, rec in enumerate(snapshot.stage1_candidates, start=1)
        }

        stage1_dtos = [
            RecommendationItemDTO(
                restaurant=RestaurantDTO(
                    restaurant_id=rec.restaurant.restaurant_id,
                    name=rec.restaurant.name,
                    cuisine=rec.restaurant.cuisine,
                    price_tier=rec.restaurant.price_tier,
                    rating=rec.restaurant.rating,
                    avg_delivery_min=rec.restaurant.avg_delivery_min,
                    open_hour=rec.restaurant.open_hour,
                    close_hour=rec.restaurant.close_hour,
                ),
                score=round(rec.score, 6),
            )
            for rec in snapshot.stage1_candidates
        ]

        stage2_dtos: list[RankedItemInspectionDTO] = []
        for s2_rank, rec in enumerate(snapshot.stage2_ranked, start=1):
            s1_info = stage1_rank_by_id.get(rec.restaurant.restaurant_id)
            s1_rank = s1_info[0] if s1_info is not None else None
            s1_score = round(s1_info[1], 6) if s1_info is not None else None
            rank_delta = (s1_rank - s2_rank) if s1_rank is not None else None
            features = (
                feature_explainer(snapshot.user, rec.restaurant, s1_score or 0.0)
                if feature_explainer is not None
                else {}
            )
            stage2_dtos.append(
                RankedItemInspectionDTO(
                    restaurant=RestaurantDTO(
                        restaurant_id=rec.restaurant.restaurant_id,
                        name=rec.restaurant.name,
                        cuisine=rec.restaurant.cuisine,
                        price_tier=rec.restaurant.price_tier,
                        rating=rec.restaurant.rating,
                        avg_delivery_min=rec.restaurant.avg_delivery_min,
                        open_hour=rec.restaurant.open_hour,
                        close_hour=rec.restaurant.close_hour,
                    ),
                    stage1_rank=s1_rank,
                    stage2_rank=s2_rank,
                    rank_delta=rank_delta,
                    stage1_score=s1_score,
                    stage2_score=round(rec.score, 6),
                    features=features,
                )
            )

        user_point_2d = (
            user_point_provider(payload.user_id, payload.hour_of_day, payload.day_of_week)
            if user_point_provider is not None
            else None
        )
        t = snapshot.timings_ms
        return FunnelInspectResponse(
            user=UserSummaryDTO(
                user_id=snapshot.user.user_id,
                avg_ticket=snapshot.user.avg_ticket,
                preferred_cuisine=snapshot.user.preferred_cuisine,
            ),
            hour_of_day=payload.hour_of_day,
            day_of_week=payload.day_of_week,
            filtered_out_count=snapshot.filtered_out_count,
            stage1_candidates=stage1_dtos,
            stage2_ranked=stage2_dtos,
            timings_ms=StageTimingsDTO(
                user_lookup_ms=t.user_lookup_ms,
                user_tower_ms=t.user_tower_ms,
                faiss_search_ms=t.faiss_search_ms,
                enrichment_ms=t.enrichment_ms,
                ranking_ms=t.ranking_ms,
                total_ms=t.total_ms,
                cache_hit=t.cache_hit,
            ),
            user_point_2d=user_point_2d,
        )

    @app.delete(
        "/cache/users/{user_id}",
        response_model=CacheEvictResponse,
        tags=["cache"],
        dependencies=[Depends(verify_api_key)],
    )
    def evict_user_cache(user_id: str) -> CacheEvictResponse:
        if feature_store_provider is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="FeatureStore is not configured.",
            )
        evicted = feature_store_provider().delete_user_features(user_id)
        return CacheEvictResponse(user_id=user_id, evicted=evicted)

    @app.get("/inspect/epochs", response_model=TrainingEpochsResponse, tags=["inspection"])
    def inspect_training_epochs() -> TrainingEpochsResponse:
        if epochs_provider is None:
            return TrainingEpochsResponse(epochs=[])
        return TrainingEpochsResponse(epochs=epochs_provider())

    @app.get("/inspect/logq-ab", response_model=LogQComparisonResponse, tags=["inspection"])
    def inspect_logq_ab() -> LogQComparisonResponse:
        report = logq_ab_provider() if logq_ab_provider is not None else None
        if report is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="LogQ A/B comparison artifact not found. Run the offline CLI trainer first.",
            )
        return report

    return app
