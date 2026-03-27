"""
Ingest routes — document submission and job-status polling.

Endpoints
---------
POST /ingest
    Enqueue a background ingestion job via ARQ.  Returns immediately with a
    job_id the caller can use to poll status.

GET  /ingest/jobs/{job_id}
    Poll the status of a previously enqueued job.  ARQ stores job metadata in
    Redis under ``arq:job:<job_id>``; this endpoint reads that key and maps
    it to the ``JobStatusResponse`` schema.

Error handling
--------------
• 422 Unprocessable Entity — Pydantic validation (FastAPI built-in).
• 400 Bad Request         — Missing source_path / source_url.
• 404 Not Found           — Unknown job_id.
• 503 Service Unavailable — Redis / ARQ pool unavailable.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request, status

from kb_rag.api.schemas import (
    IngestRequest,
    IngestResponse,
    JobStatus,
    JobStatusResponse,
    SourceType,
)
from kb_rag.config import get_settings

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingest"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


async def _get_arq_pool() -> Any:
    """Open an ARQ Redis pool from the current settings.

    Returns:
        ArqRedis: Connected ARQ pool.

    Raises:
        HTTPException: 503 if the Redis pool cannot be created.
    """
    try:
        import arq  # type: ignore[import]
        from arq.connections import RedisSettings as ArqRedisSettings  # type: ignore[import]

        settings = get_settings()
        arq_cfg = settings.redis.arq_settings
        pool = await arq.create_pool(
            ArqRedisSettings(**{k: v for k, v in arq_cfg.items() if v is not None})
        )
        return pool
    except Exception as exc:  # noqa: BLE001
        logger.error("arq_pool_unavailable", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Task queue is unavailable. Please try again later.",
        ) from exc


# ---------------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=IngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue a document ingestion job",
    description=(
        "Submit a document (PDF, Markdown, web URL, or Notion export) for "
        "asynchronous ingestion. The job is queued via ARQ and processed in "
        "the background. Poll ``GET /ingest/jobs/{job_id}`` for status."
    ),
)
async def enqueue_ingest(body: IngestRequest, request: Request) -> IngestResponse:
    """Validate the request and enqueue an ARQ ingest task.

    Args:
        body: Validated request body.
        request: Starlette request (for request_id extraction).

    Returns:
        IngestResponse: Job ID and initial pending status.

    Raises:
        HTTPException 400: If neither source_path nor source_url is provided.
        HTTPException 503: If ARQ pool is unavailable.
    """
    # Validate that at least one source is provided
    if body.source_type in {SourceType.PDF, SourceType.MARKDOWN} and not body.source_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"source_path is required for source_type='{body.source_type.value}'.",
        )
    if body.source_type in {SourceType.WEB, SourceType.NOTION} and not body.source_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"source_url is required for source_type='{body.source_type.value}'.",
        )

    pool = await _get_arq_pool()
    try:
        job = await pool.enqueue_job(
            "ingest_document",
            source_type=body.source_type.value,
            source_path=body.source_path,
            source_url=body.source_url,
            title=body.title,
            extra_metadata=body.metadata,
        )
    finally:
        await pool.aclose()

    job_id: str = job.job_id

    logger.info(
        "ingest_job_enqueued",
        job_id=job_id,
        source_type=body.source_type.value,
        request_id=_get_request_id(request),
    )

    return IngestResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        message=f"Ingestion job queued. Poll /ingest/jobs/{job_id} for status.",
    )


# ---------------------------------------------------------------------------
# GET /ingest/jobs/{job_id}
# ---------------------------------------------------------------------------


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Poll ingest job status",
    description="Return the current lifecycle state of an ingest job.",
)
async def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
    """Read job state from ARQ's Redis storage.

    ARQ serialises job state as JSON under ``arq:job:<job_id>``. We decode
    that payload and map it to our ``JobStatusResponse`` schema.

    Args:
        job_id: ARQ job identifier.
        request: Starlette request (for request_id extraction).

    Returns:
        JobStatusResponse: Current job state.

    Raises:
        HTTPException 404: If the job_id is unknown.
        HTTPException 503: If Redis is unavailable.
    """
    try:
        import arq  # type: ignore[import]
        from arq.connections import RedisSettings as ArqRedisSettings  # type: ignore[import]

        settings = get_settings()
        arq_cfg = settings.redis.arq_settings
        pool = await arq.create_pool(
            ArqRedisSettings(**{k: v for k, v in arq_cfg.items() if v is not None})
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Task queue is unavailable.",
        ) from exc

    try:
        job = arq.jobs.Job(job_id=job_id, redis=pool)
        info = await job.info()
    finally:
        await pool.aclose()

    if info is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found. Jobs expire after 24 hours.",
        )

    # Map ARQ job state to our enum
    arq_status = str(getattr(info, "status", "")).lower()
    status_map: dict[str, JobStatus] = {
        "queued": JobStatus.PENDING,
        "deferred": JobStatus.PENDING,
        "in_progress": JobStatus.RUNNING,
        "complete": JobStatus.COMPLETE,
        "not_found": JobStatus.FAILED,
    }
    job_status = status_map.get(arq_status, JobStatus.PENDING)

    # Extract result payload written by the worker
    result: dict[str, Any] = {}
    if info.result is not None:
        try:
            result = json.loads(info.result) if isinstance(info.result, str) else info.result
        except (ValueError, TypeError):
            result = {}

    if result.get("error"):
        job_status = JobStatus.FAILED

    return JobStatusResponse(
        job_id=job_id,
        status=job_status,
        created_at=datetime.fromtimestamp(info.enqueue_time, tz=timezone.utc)
        if getattr(info, "enqueue_time", None)
        else None,
        started_at=datetime.fromtimestamp(info.start_ms / 1000, tz=timezone.utc)
        if getattr(info, "start_ms", None)
        else None,
        completed_at=datetime.fromtimestamp(info.finish_ms / 1000, tz=timezone.utc)
        if getattr(info, "finish_ms", None)
        else None,
        document_id=result.get("document_id"),
        chunk_count=result.get("chunk_count"),
        error=result.get("error"),
    )
