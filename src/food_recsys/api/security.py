"""Security and observability middlewares: API Key auth, Rate Limiting, Request ID."""

import hmac
import logging
import threading
import time
from collections import deque
from uuid import uuid4

from fastapi import Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from food_recsys.infrastructure.observability import (
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    request_id_ctx,
)

logger = logging.getLogger("food_recsys.http")


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client IP / API key."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Propagates X-Request-ID, logs structured access lines, and records Prometheus metrics."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid4().hex[:12]}"
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_s = time.perf_counter() - start
            request_id_ctx.reset(token)

        path = request.url.path
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=path,
            status=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(
            method=request.method,
            path=path,
        ).observe(duration_s)

        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request",
            extra={
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "duration_ms": round(duration_s * 1000.0, 2),
            },
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rejects excessive traffic with HTTP 429 and Retry-After header."""

    def __init__(self, app: ASGIApp, limiter: InMemoryRateLimiter) -> None:
        super().__init__(app)
        self._limiter = limiter

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path in {"/health", "/metrics"}:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        key = request.headers.get("X-API-Key") or client_ip
        allowed, retry_after = self._limiter.allow(key)
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error_code": "rate_limit_exceeded",
                    "message": "Too many requests. Please retry later.",
                    "request_id": request_id_ctx.get(),
                },
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)


def make_api_key_verifier(expected_api_key: str | None) -> object:
    """Create a FastAPI dependency checking X-API-Key in constant time."""

    def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if not expected_api_key:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, expected_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    return verify_api_key
