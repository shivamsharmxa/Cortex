"""
Custom ASGI middleware for the kb-rag API.

Middleware stack (applied in order)
------------------------------------
1. RequestIDMiddleware  — injects a UUID ``X-Request-ID`` header on every
   request/response so distributed traces can be correlated in logs.
2. TimingMiddleware     — records total request wall-clock time and appends
   an ``X-Process-Time-Ms`` response header for observability dashboards.

Both middleware classes follow the ASGI ``BaseHTTPMiddleware`` protocol so
they compose with any other Starlette / FastAPI middleware.
"""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

logger = structlog.get_logger(__name__)

_REQUEST_ID_HEADER = "X-Request-ID"
_PROCESS_TIME_HEADER = "X-Process-Time-Ms"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Inject a UUID request-ID into every request and response.

    If the incoming request already carries an ``X-Request-ID`` header (e.g.
    from an upstream proxy), that value is reused; otherwise a new UUID4 is
    generated.  The ID is stored in ``request.state.request_id`` so route
    handlers can include it in structured log entries.

    Args:
        app: The wrapped ASGI application.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Process the request and attach a request-ID.

        Args:
            request: Incoming HTTP request.
            call_next: Next middleware / route handler in the chain.

        Returns:
            Response: The upstream response with ``X-Request-ID`` header set.
        """
        request_id = request.headers.get(_REQUEST_ID_HEADER) or str(uuid.uuid4())
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers[_REQUEST_ID_HEADER] = request_id
        return response


class TimingMiddleware(BaseHTTPMiddleware):
    """Record total request latency and expose it as a response header.

    Appends ``X-Process-Time-Ms`` to every response with the wall-clock
    milliseconds consumed by the entire handler chain (not including network
    I/O).  Also emits a structured log line at INFO level with method, path,
    status, and latency so dashboards can derive p50/p95/p99 histograms from
    log streams without a separate metrics sink.

    Args:
        app: The wrapped ASGI application.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Process the request and record latency.

        Args:
            request: Incoming HTTP request.
            call_next: Next middleware / route handler in the chain.

        Returns:
            Response: The upstream response with ``X-Process-Time-Ms`` set.
        """
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        response.headers[_PROCESS_TIME_HEADER] = str(elapsed_ms)

        request_id = getattr(request.state, "request_id", None)
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
            request_id=request_id,
        )
        return response
