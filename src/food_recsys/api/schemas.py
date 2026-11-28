"""HTTP request and response DTOs for the FastAPI serving layer."""

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness response for GET /health."""

    status: str = "ok"


class RecommendRequest(BaseModel):
    """Payload for POST /recommend and POST /inspect/funnel."""

    user_id: str = Field(min_length=1, examples=["u_0001"])
    hour_of_day: int = Field(ge=0, le=23, examples=[20])
    day_of_week: int = Field(ge=0, le=6, examples=[4])
    top_k: int = Field(default=10, ge=1, le=50, examples=[10])
    diversity_lambda: float = Field(default=0.0, ge=0.0, le=1.0, examples=[0.0])
    max_per_category: int | None = Field(default=None, ge=1, le=20, examples=[2])


class RestaurantDTO(BaseModel):
    """Serialized restaurant catalog metadata."""

    restaurant_id: str
    name: str
    cuisine: str
    price_tier: int
    rating: float
    avg_delivery_min: int
    open_hour: int
    close_hour: int


class RecommendationItemDTO(BaseModel):
    """Single recommended restaurant with its cosine similarity score."""

    restaurant: RestaurantDTO
    score: float


class StageTimingsDTO(BaseModel):
    """Per-stage serving latency breakdown in milliseconds."""

    user_lookup_ms: float
    user_tower_ms: float
    faiss_search_ms: float
    enrichment_ms: float
    ranking_ms: float
    total_ms: float
    cache_hit: bool = False


class RecommendResponse(BaseModel):
    """Ranked list of restaurant recommendations for the requested context."""

    user_id: str
    hour_of_day: int
    day_of_week: int
    recommendations: list[RecommendationItemDTO]
    timings_ms: StageTimingsDTO
    user_point_2d: tuple[float, float] | None = None


class UserSummaryDTO(BaseModel):
    """Lightweight user profile for demo selection."""

    user_id: str
    avg_ticket: float
    preferred_cuisine: str


class EmbeddingPointDTO(BaseModel):
    """2D PCA projection of a restaurant embedding for visualization."""

    restaurant_id: str
    name: str
    cuisine: str
    x: float
    y: float


class CreateOrderRequest(BaseModel):
    """Payload for POST /orders."""

    user_id: str = Field(min_length=1, examples=["u_0001"])
    restaurant_id: str = Field(min_length=1, examples=["r_0001"])
    order_value: float = Field(gt=0.0, examples=[55.0])


class OrderDTO(BaseModel):
    """Serialized online order record."""

    order_id: str
    user_id: str
    restaurant_id: str
    order_value: float
    created_at: datetime


class CreateOrderResponse(BaseModel):
    """Response returned after recording an order and refreshing user features."""

    order: OrderDTO
    updated_user: UserSummaryDTO
    idempotent_replay: bool = False


class BatchOrderItem(BaseModel):
    """Single item inside a batch ingestion request."""

    user_id: str = Field(min_length=1)
    restaurant_id: str = Field(min_length=1)
    order_value: float = Field(gt=0.0)
    idempotency_key: str = Field(min_length=1, max_length=128)


class BatchOrderRequest(BaseModel):
    """Bounded batch payload for POST /ingest/orders (max 500 items)."""

    orders: list[BatchOrderItem] = Field(min_length=1, max_length=500)


class BatchOrderResponse(BaseModel):
    """Summary of a batch ingestion call."""

    created_count: int
    replay_count: int
    results: list[CreateOrderResponse]


class AsyncOrderAcceptedResponse(BaseModel):
    """Response for 202 Accepted async order ingestion into Redis Streams."""

    status: str = "accepted"
    event_id: str
    idempotency_key: str


class RankedItemInspectionDTO(BaseModel):
    """Stage-2 ranked item annotated with Stage-1 rank delta and cross-features."""

    restaurant: RestaurantDTO
    stage1_rank: int | None
    stage2_rank: int
    rank_delta: int | None
    stage1_score: float | None
    stage2_score: float
    features: dict[str, float]


class FunnelInspectResponse(BaseModel):
    """Full Funnel X-Ray response for POST /inspect/funnel."""

    user: UserSummaryDTO
    hour_of_day: int
    day_of_week: int
    filtered_out_count: int
    stage1_candidates: list[RecommendationItemDTO]
    stage2_ranked: list[RankedItemInspectionDTO]
    timings_ms: StageTimingsDTO
    user_point_2d: tuple[float, float] | None = None


class CacheEvictResponse(BaseModel):
    """Response for DELETE /cache/users/{user_id}."""

    user_id: str
    evicted: bool


class EpochSnapshotDTO(BaseModel):
    """Single Training Time Machine checkpoint with 2D PCA item coordinates."""

    epoch: int
    train_loss: float
    recall_at_k: float
    ndcg_at_k: float
    points: list[EmbeddingPointDTO]


class TrainingEpochsResponse(BaseModel):
    """Response for GET /inspect/epochs."""

    epochs: list[EpochSnapshotDTO]


class TopRecommendedItemDTO(BaseModel):
    """Frequently recommended item inside the LogQ A/B bias breakdown."""

    restaurant_id: str
    name: str
    cuisine: str
    recommended_pct: float


class LogQVariantDTO(BaseModel):
    """Metrics and popularity concentration for one LogQ A/B variant."""

    use_logq: bool
    recall_at_k: float
    ndcg_at_k: float
    catalog_coverage: float
    avg_recommended_popularity: float
    top_items: list[TopRecommendedItemDTO]


class LogQComparisonResponse(BaseModel):
    """Response for GET /inspect/logq-ab comparing LogQ ON vs. OFF."""

    k: int
    with_logq: LogQVariantDTO
    without_logq: LogQVariantDTO
    delta_recall_at_k: float
    delta_ndcg_at_k: float
    delta_coverage: float
