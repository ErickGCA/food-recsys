"""FastAPI application factory and thin HTTP route definitions."""

from collections.abc import Callable

from fastapi import Depends, FastAPI

from food_recsys.api.schemas import (
    HealthResponse,
    RecommendationItemDTO,
    RecommendRequest,
    RecommendResponse,
    RestaurantDTO,
)
from food_recsys.application.recommend_service import RecommendService


def create_app(service_provider: Callable[[], RecommendService]) -> FastAPI:
    """Build a FastAPI application with injected RecommendService dependency."""
    app = FastAPI(
        title="Food RecSys API",
        version="0.1.0",
        description="Two-Tower + FAISS food delivery recommendation API.",
    )

    def get_recommend_service() -> RecommendService:
        return service_provider()

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/recommend", response_model=RecommendResponse, tags=["recommendations"])
    def recommend(
        payload: RecommendRequest,
        service: RecommendService = Depends(get_recommend_service),
    ) -> RecommendResponse:
        recs = service.recommend(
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
                ),
                score=round(rec.score, 6),
            )
            for rec in recs
        ]
        return RecommendResponse(
            user_id=payload.user_id,
            hour_of_day=payload.hour_of_day,
            day_of_week=payload.day_of_week,
            recommendations=items,
        )

    return app
