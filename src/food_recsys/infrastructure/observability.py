"""Structured JSON logging with request correlation IDs and Prometheus metrics."""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime

from prometheus_client import Counter, Histogram

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

HTTP_REQUESTS_TOTAL = Counter(
    "recsys_http_requests_total",
    "Total HTTP requests handled by Food RecSys API.",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "recsys_http_request_duration_seconds",
    "End-to-end HTTP request latency in seconds.",
    ["method", "path"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
ORDERS_INGESTED_TOTAL = Counter(
    "recsys_orders_ingested_total",
    "Total online order ingestion outcomes.",
    ["outcome"],
)
STAGE_LATENCY_MS = Histogram(
    "recsys_stage_latency_ms",
    "Per-stage recommendation latency in milliseconds.",
    ["stage"],
    buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0),
)


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with timestamp and request_id."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": record.getMessage(),
        }
        for key in ("method", "path", "status", "duration_ms", "user_id", "error"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        return json.dumps(payload, default=str)


def configure_structured_logging(level: int = logging.INFO) -> None:
    """Attach JSON formatter to the food_recsys root logger once."""
    root = logging.getLogger("food_recsys")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root.addHandler(handler)
    root.setLevel(level)
