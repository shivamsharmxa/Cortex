"""
Prometheus metrics for kb-rag.

Metric catalogue
----------------
Ingestion
    kb_rag_ingest_documents_total       Counter  — documents successfully ingested
    kb_rag_ingest_chunks_total          Counter  — chunks written to vector store
    kb_rag_ingest_errors_total          Counter  — ingestion task failures (by stage)
    kb_rag_ingest_duration_seconds      Histogram — end-to-end task wall-clock time

Query pipeline
    kb_rag_queries_total                Counter  — queries received (by status: ok|error)
    kb_rag_query_duration_seconds       Histogram — full pipeline latency
    kb_rag_retrieval_duration_seconds   Histogram — hybrid-retrieval stage latency
    kb_rag_rerank_duration_seconds      Histogram — rerank stage latency
    kb_rag_generation_duration_seconds  Histogram — LLM generation stage latency
    kb_rag_guardrail_duration_seconds   Histogram — guardrail stage latency

Faithfulness / guardrail
    kb_rag_faithfulness_score           Histogram — per-query faithfulness score
    kb_rag_guardrail_triggered_total    Counter  — queries where guardrail was triggered
    kb_rag_guardrail_failed_total       Counter  — queries that fell below threshold

Embedding cache
    kb_rag_embedding_cache_hits_total   Counter  — Redis cache hits
    kb_rag_embedding_cache_misses_total Counter  — Redis cache misses

Knowledge-base size (gauges updated after each ingest)
    kb_rag_document_count               Gauge    — total documents in the DB
    kb_rag_chunk_count                  Gauge    — total chunks in the DB

Usage
-----
    from kb_rag.observability.metrics import METRICS, timed

    METRICS.ingest_documents.inc()

    with timed(METRICS.query_duration):
        result = await run_query(...)

    # FastAPI route that exposes /metrics for Prometheus scraping:
    from kb_rag.observability.metrics import metrics_router
    app.include_router(metrics_router)
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Generator

import structlog
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from prometheus_client import (  # type: ignore[import]
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Shared registry
# ---------------------------------------------------------------------------

_registry = CollectorRegistry(auto_describe=True)

# Histogram buckets for latency (seconds)
_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

# Histogram buckets for scores in [0, 1]
_SCORE_BUCKETS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Metrics:
    """Container for all kb-rag Prometheus metrics."""

    # Ingestion
    ingest_documents: Counter
    ingest_chunks: Counter
    ingest_errors: Counter
    ingest_duration: Histogram

    # Query pipeline
    queries: Counter
    query_duration: Histogram
    retrieval_duration: Histogram
    rerank_duration: Histogram
    generation_duration: Histogram
    guardrail_duration: Histogram

    # Faithfulness / guardrail
    faithfulness_score: Histogram
    guardrail_triggered: Counter
    guardrail_failed: Counter

    # Embedding cache
    embedding_cache_hits: Counter
    embedding_cache_misses: Counter

    # KB-size gauges
    document_count: Gauge
    chunk_count: Gauge


def _build_metrics(registry: CollectorRegistry) -> _Metrics:
    """Construct all metrics and register them.

    Args:
        registry: Prometheus registry to register metrics with.

    Returns:
        _Metrics: Frozen dataclass with all metric objects.
    """
    return _Metrics(
        # ── Ingestion ─────────────────────────────────────────────────────
        ingest_documents=Counter(
            "kb_rag_ingest_documents_total",
            "Total documents successfully ingested",
            registry=registry,
        ),
        ingest_chunks=Counter(
            "kb_rag_ingest_chunks_total",
            "Total chunks written to the vector store",
            registry=registry,
        ),
        ingest_errors=Counter(
            "kb_rag_ingest_errors_total",
            "Ingestion task failures",
            ["stage"],
            registry=registry,
        ),
        ingest_duration=Histogram(
            "kb_rag_ingest_duration_seconds",
            "End-to-end ingestion task wall-clock time",
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        ),
        # ── Query pipeline ────────────────────────────────────────────────
        queries=Counter(
            "kb_rag_queries_total",
            "Total queries received",
            ["status"],
            registry=registry,
        ),
        query_duration=Histogram(
            "kb_rag_query_duration_seconds",
            "Full pipeline latency per query",
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        ),
        retrieval_duration=Histogram(
            "kb_rag_retrieval_duration_seconds",
            "Hybrid-retrieval stage latency",
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        ),
        rerank_duration=Histogram(
            "kb_rag_rerank_duration_seconds",
            "Rerank stage latency",
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        ),
        generation_duration=Histogram(
            "kb_rag_generation_duration_seconds",
            "LLM generation stage latency",
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        ),
        guardrail_duration=Histogram(
            "kb_rag_guardrail_duration_seconds",
            "Faithfulness guardrail stage latency",
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        ),
        # ── Faithfulness / guardrail ──────────────────────────────────────
        faithfulness_score=Histogram(
            "kb_rag_faithfulness_score",
            "Per-query faithfulness score distribution (0.0 – 1.0)",
            buckets=_SCORE_BUCKETS,
            registry=registry,
        ),
        guardrail_triggered=Counter(
            "kb_rag_guardrail_triggered_total",
            "Queries where at least one guardrail stage was triggered",
            registry=registry,
        ),
        guardrail_failed=Counter(
            "kb_rag_guardrail_failed_total",
            "Queries whose faithfulness score fell below the threshold",
            registry=registry,
        ),
        # ── Embedding cache ───────────────────────────────────────────────
        embedding_cache_hits=Counter(
            "kb_rag_embedding_cache_hits_total",
            "Redis embedding cache hits",
            registry=registry,
        ),
        embedding_cache_misses=Counter(
            "kb_rag_embedding_cache_misses_total",
            "Redis embedding cache misses",
            registry=registry,
        ),
        # ── KB-size gauges ────────────────────────────────────────────────
        document_count=Gauge(
            "kb_rag_document_count",
            "Total documents currently stored in the knowledge base",
            registry=registry,
        ),
        chunk_count=Gauge(
            "kb_rag_chunk_count",
            "Total chunks currently stored in the knowledge base",
            registry=registry,
        ),
    )


# Module-level singleton — import and use directly:
#   from kb_rag.observability.metrics import METRICS
METRICS: _Metrics = _build_metrics(_registry)


# ---------------------------------------------------------------------------
# Timing context manager
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def timed(histogram: Histogram) -> Generator[None, None, None]:
    """Context manager that observes wall-clock time into a Histogram.

    Args:
        histogram: The Prometheus Histogram to record into.

    Yields:
        None
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        histogram.observe(time.perf_counter() - start)


# ---------------------------------------------------------------------------
# FastAPI router for /metrics
# ---------------------------------------------------------------------------

metrics_router = APIRouter(tags=["ops"])


@metrics_router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Prometheus metrics scrape endpoint",
    description=(
        "Exposes all kb-rag Prometheus metrics in the standard text exposition "
        "format for scraping by a Prometheus server."
    ),
)
def prometheus_metrics() -> PlainTextResponse:
    """Return all registered metrics in Prometheus text format.

    Returns:
        PlainTextResponse: Prometheus text exposition format payload.
    """
    data = generate_latest(_registry)
    return PlainTextResponse(content=data, media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Gauge update helper (called after each ingest)
# ---------------------------------------------------------------------------


async def refresh_size_gauges() -> None:
    """Query PostgreSQL for current document/chunk counts and update gauges.

    Called after each successful ingest so the Prometheus gauges stay current.
    Silently skips if the DB is unreachable — stale gauges are preferable to
    crashing the worker.
    """
    try:
        from sqlalchemy import func, select

        from kb_rag.storage.models import Chunk, Document
        from kb_rag.storage.vector_store import _session

        async with _session() as session:
            doc_count: int = (
                await session.execute(select(func.count()).select_from(Document))
            ).scalar_one()
            chunk_count: int = (
                await session.execute(select(func.count()).select_from(Chunk))
            ).scalar_one()

        METRICS.document_count.set(doc_count)
        METRICS.chunk_count.set(chunk_count)

        logger.debug(
            "size_gauges_refreshed",
            documents=doc_count,
            chunks=chunk_count,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("size_gauge_refresh_failed", error=str(exc))
