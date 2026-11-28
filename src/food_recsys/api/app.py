"""FastAPI application factory and thin HTTP route definitions."""

from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse

from food_recsys.api.schemas import (
    CreateOrderRequest,
    CreateOrderResponse,
    EmbeddingPointDTO,
    HealthResponse,
    OrderDTO,
    RecommendationItemDTO,
    RecommendRequest,
    RecommendResponse,
    RestaurantDTO,
    StageTimingsDTO,
    UserSummaryDTO,
)
from food_recsys.application.order_service import OrderService, RestaurantNotFoundError
from food_recsys.application.recommend_service import RecommendService

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def create_app(
    service_provider: Callable[[], RecommendService],
    users_provider: Callable[[], list[UserSummaryDTO]] | None = None,
    embeddings_provider: Callable[[], list[EmbeddingPointDTO]] | None = None,
    order_service_provider: Callable[[], OrderService] | None = None,
    user_point_provider: Callable[[str, int, int], tuple[float, float]] | None = None,
) -> FastAPI:
    """Build a FastAPI application with injected RecommendService dependency."""
    app = FastAPI(
        title="Food RecSys API",
        version="0.1.0",
        description="Two-Tower + FAISS food delivery recommendation API.",
    )

    def get_recommend_service() -> RecommendService:
        return service_provider()

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo_ui() -> HTMLResponse:
        return HTMLResponse(content=_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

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
        )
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
            ),
            user_point_2d=user_point_2d,
        )

    @app.post(
        "/orders",
        response_model=CreateOrderResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["orders"],
    )
    def create_order(payload: CreateOrderRequest) -> CreateOrderResponse:
        if order_service_provider is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OrderService is not configured.",
            )
        order_service = order_service_provider()
        try:
            order, updated_user = order_service.record_order(
                user_id=payload.user_id,
                restaurant_id=payload.restaurant_id,
                order_value=payload.order_value,
            )
        except RestaurantNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        return CreateOrderResponse(
            order=OrderDTO(
                order_id=order.order_id,
                user_id=order.user_id,
                restaurant_id=order.restaurant_id,
                order_value=order.order_value,
                created_at=order.created_at,
            ),
            updated_user=UserSummaryDTO(
                user_id=updated_user.user_id,
                avg_ticket=updated_user.avg_ticket,
                preferred_cuisine=updated_user.preferred_cuisine,
            ),
        )

    return app
