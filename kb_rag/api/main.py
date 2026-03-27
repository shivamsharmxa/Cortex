"""
FastAPI application entry point for kb-rag.

Application lifecycle
---------------------
Startup  — initialise structlog, verify database connection, rebuild BM25
           index from PostgreSQL if the Redis snapshot is absent.
Shutdown — nothing required (connections are managed by context managers).

Middleware stack (innermost → outermost)
-----------------------------------------
1. CORSMiddleware       — allow configured origins (API_CORS_ORIGINS)
2. TimingMiddleware     — append X-Process-Time-Ms to every response
3. RequestIDMiddleware  — inject / propagate X-Request-ID

Error handlers
--------------
• RequestValidationError  → 422 with structured ErrorDetail body
• HTTPException           → proxied through with ErrorDetail envelope
• Unhandled Exception     → 500 with generic message (details logged)

Routes
------
GET  /health          — liveness / readiness probe
GET  /metrics         — Prometheus scrape endpoint
POST /ingest          — enqueue document ingestion
GET  /ingest/jobs/:id — poll job status
POST /query           — synchronous RAG query
POST /query/stream    — Server-Sent Events streaming query
WS   /query/ws        — WebSocket streaming query
GET  /sources         — list documents
GET  /sources/:id     — document detail
DEL  /sources/:id     — delete document
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from kb_rag.api.middleware import RequestIDMiddleware, TimingMiddleware
from kb_rag.api.routes import ingest as ingest_router
from kb_rag.api.routes import query as query_router
from kb_rag.api.routes import sources as sources_router
from kb_rag.api.schemas import ComponentStatus, ErrorDetail, HealthResponse
from kb_rag.config import get_settings
from kb_rag.observability.logging import configure_logging
from kb_rag.observability.metrics import metrics_router

logger = structlog.get_logger(__name__)

# Recorded at process start for the /health uptime field
_START_TIME = time.time()

_VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan context — startup and shutdown hooks.

    On startup:
    - Configure structured logging.
    - Verify PostgreSQL connectivity (fail fast if DB is unreachable).
    - Warm up the BM25 index from PostgreSQL if the Redis snapshot is absent.

    Args:
        app: The FastAPI application instance.

    Yields:
        None: Control is yielded to the application.
    """
    settings = get_settings()
    configure_logging(settings.log_format, settings.log_level)

    logger.info(
        "kb_rag_starting",
        version=_VERSION,
        environment=settings.environment,
    )

    # ── Verify PostgreSQL ─────────────────────────────────────────────────
    try:
        from sqlalchemy import text

        from kb_rag.storage.vector_store import _session

        async with _session() as session:
            await session.execute(text("SELECT 1"))
        logger.info("postgres_ok")
    except Exception as exc:  # noqa: BLE001
        logger.error("postgres_unavailable", error=str(exc))
        # Non-fatal in development; fatal in production
        if settings.is_production:
            raise

    # ── Warm up BM25 index ────────────────────────────────────────────────
    try:
        from kb_rag.storage.bm25_store import BM25Store
        from kb_rag.storage.vector_store import _get_engine

        engine = _get_engine()
        from sqlalchemy.ext.asyncio import async_sessionmaker

        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        bm25 = BM25Store()
        await bm25.rebuild_from_db(session_factory)
        logger.info("bm25_index_ready")
    except Exception as exc:  # noqa: BLE001
        logger.warning("bm25_warmup_failed", error=str(exc))

    logger.info("kb_rag_started", version=_VERSION)
    yield

    logger.info("kb_rag_stopped")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application.

    Returns:
        FastAPI: Fully wired application ready to serve requests.
    """
    settings = get_settings()

    app = FastAPI(
        title="kb-rag API",
        description=(
            "Personal Knowledge Base RAG system — ingest documents, query "
            "them with hybrid retrieval, and receive cited answers."
        ),
        version=_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        debug=settings.api.debug,
    )

    # ── Middleware (applied outermost-first in add_middleware order) ───────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(TimingMiddleware)
    app.add_middleware(RequestIDMiddleware)

    # ── Error handlers ────────────────────────────────────────────────────
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorDetail(
                error="validation_error",
                message="Request body failed validation.",
                request_id=request_id,
                detail=exc.errors(),
            ).model_dump(),
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorDetail(
                error="http_error",
                message=str(exc.detail),
                request_id=request_id,
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "unhandled_exception",
            request_id=request_id,
            path=request.url.path,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorDetail(
                error="internal_error",
                message="An unexpected error occurred. Please try again later.",
                request_id=request_id,
            ).model_dump(),
        )

    # ── Routes ────────────────────────────────────────────────────────────
    app.include_router(ingest_router.router)
    app.include_router(query_router.router)
    app.include_router(sources_router.router)
    app.include_router(metrics_router)

    # ── Health endpoint ───────────────────────────────────────────────────
    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["ops"],
        summary="Liveness / readiness probe",
    )
    async def health(request: Request) -> HealthResponse:
        """Check the health of all infrastructure components.

        Args:
            request: Starlette request.

        Returns:
            HealthResponse: Aggregated component status.
        """
        components: dict[str, ComponentStatus] = {}
        overall_ok = True

        # PostgreSQL ping
        try:
            from sqlalchemy import text

            from kb_rag.storage.vector_store import _session

            t0 = time.perf_counter()
            async with _session() as session:
                await session.execute(text("SELECT 1"))
            pg_ms = round((time.perf_counter() - t0) * 1000, 2)
            components["postgres"] = ComponentStatus(status="ok", latency_ms=pg_ms)
        except Exception as exc:  # noqa: BLE001
            components["postgres"] = ComponentStatus(
                status="unavailable", detail=str(exc)
            )
            overall_ok = False

        # Redis ping
        try:
            import redis.asyncio as aioredis  # type: ignore[import]

            settings_obj = get_settings()
            t0 = time.perf_counter()
            r = aioredis.from_url(settings_obj.redis.url)
            await r.ping()
            await r.aclose()
            redis_ms = round((time.perf_counter() - t0) * 1000, 2)
            components["redis"] = ComponentStatus(status="ok", latency_ms=redis_ms)
        except Exception as exc:  # noqa: BLE001
            components["redis"] = ComponentStatus(
                status="unavailable", detail=str(exc)
            )
            overall_ok = False

        # ChromaDB ping (optional)
        try:
            settings_obj = get_settings()
            if settings_obj.chroma.use_as_primary:
                import chromadb  # type: ignore[import]

                t0 = time.perf_counter()
                client = chromadb.HttpClient(
                    host=settings_obj.chroma.host,
                    port=settings_obj.chroma.port,
                )
                client.heartbeat()
                chroma_ms = round((time.perf_counter() - t0) * 1000, 2)
                components["chroma"] = ComponentStatus(
                    status="ok", latency_ms=chroma_ms
                )
        except Exception as exc:  # noqa: BLE001
            components["chroma"] = ComponentStatus(
                status="unavailable", detail=str(exc)
            )
            # Chroma failure is non-fatal unless it's the primary store
            if get_settings().chroma.use_as_primary:
                overall_ok = False

        return HealthResponse(
            status="ok" if overall_ok else "degraded",
            version=_VERSION,
            environment=get_settings().environment,
            uptime_seconds=round(time.time() - _START_TIME, 2),
            components=components,
        )

    return app


# ---------------------------------------------------------------------------
# Module-level app instance (used by uvicorn / gunicorn)
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Start the uvicorn server using settings from environment.

    Invoked via the ``kb-rag-api`` console script defined in pyproject.toml.
    """
    import uvicorn  # type: ignore[import]

    settings = get_settings()
    uvicorn.run(
        "kb_rag.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        workers=settings.api.workers if not settings.api.reload else 1,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
