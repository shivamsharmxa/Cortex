"""
ARQ async task worker for kb-rag.

Responsibilities
----------------
• Defines the ``ingest_document`` ARQ task that runs the full ingestion
  pipeline inside a background worker process.
• Provides ``WorkerSettings`` so ARQ knows which functions to expose, how to
  connect to Redis, and what to do on startup / shutdown.
• Implements a **dead-letter queue** (DLQ): any task that exhausts all retries
  is serialised as JSON and pushed to the Redis list ``kb-rag:dlq`` so ops
  can inspect and replay failures.

Ingestion pipeline inside the task
-----------------------------------
1. Load       — ``LoaderFactory.get(source_type).load(source)``
2. Chunk      — ``ChunkerFactory.get(embed_model)``
3. Metadata   — ``MetadataExtractor.aextract(nodes)``
4. Embed      — ``BaseEmbedder.embed_texts(texts)``
5. Upsert     — ``VectorStore.upsert_document / upsert_chunks``
6. BM25       — ``BM25Store.add_chunks`` (rebuild index)
7. Metrics    — increment Prometheus counters + refresh size gauges

Retry strategy
--------------
ARQ retries a task when it raises ``arq.worker.Retry``.  We use exponential
back-off capped at 5 minutes:

    attempt 1 → 10 s
    attempt 2 → 40 s
    attempt 3 → 160 s  (≈ 2.7 min)

After MAX_TRIES (3) the task is marked failed and written to the DLQ.

Running the worker
------------------
    arq kb_rag.tasks.worker.WorkerSettings

Or via the ``kb-rag-worker`` console script defined in pyproject.toml.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import async_sessionmaker  # re-exported for patching in tests

from kb_rag.config import get_settings
from kb_rag.embeddings.embedder import EmbedderFactory
from kb_rag.ingestion.chunker import ChunkerFactory
from kb_rag.ingestion.loaders import LoaderFactory
from kb_rag.ingestion.metadata import MetadataExtractor
from kb_rag.observability.logging import configure_logging
from kb_rag.observability.metrics import METRICS, refresh_size_gauges
from kb_rag.storage.bm25_store import BM25Store
from kb_rag.storage.vector_store import VectorStore, _get_engine

logger = structlog.get_logger(__name__)

# Maximum number of attempts before a task is sent to the DLQ
MAX_TRIES: int = 3

# Exponential back-off delays in seconds (indexed by attempt number, 1-based)
_RETRY_DELAYS: dict[int, int] = {1: 10, 2: 40, 3: 160}

# Redis key for the dead-letter queue
_DLQ_KEY = "kb-rag:dlq"


# ---------------------------------------------------------------------------
# Dead-letter queue
# ---------------------------------------------------------------------------


async def _push_to_dlq(
    redis: Any,
    *,
    job_id: str,
    function: str,
    kwargs: dict[str, Any],
    error: str,
) -> None:
    """Serialise a failed job and push it onto the Redis DLQ list.

    Args:
        redis: ARQ/aioredis Redis connection from the worker context.
        job_id: ARQ job identifier.
        function: Name of the task function that failed.
        kwargs: Keyword arguments the task was called with.
        error: String representation of the terminal exception.
    """
    entry = json.dumps(
        {
            "job_id": job_id,
            "function": function,
            "kwargs": kwargs,
            "error": error,
            "failed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        default=str,
    )
    await redis.rpush(_DLQ_KEY, entry)
    logger.warning(
        "job_sent_to_dlq",
        job_id=job_id,
        function=function,
        error=error,
    )


# ---------------------------------------------------------------------------
# ingest_document task
# ---------------------------------------------------------------------------


async def ingest_document(
    ctx: dict[str, Any],
    *,
    source_type: str,
    source_path: str | None = None,
    source_url: str | None = None,
    title: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full document ingestion pipeline — the primary ARQ task.

    Args:
        ctx: ARQ worker context (contains ``redis``, ``job_id``, ``job_try``).
        source_type: One of ``'pdf'``, ``'markdown'``, ``'web'``, ``'notion'``.
        source_path: Local file path (pdf / markdown sources).
        source_url: Remote URL (web / notion sources).
        title: Optional title override.
        extra_metadata: Arbitrary metadata to attach to all chunks.

    Returns:
        dict: ``{"document_id": str, "chunk_count": int}`` on success.

    Raises:
        arq.worker.Retry: On retriable failure (up to MAX_TRIES).
    """
    from arq.worker import Retry  # type: ignore[import]

    job_id: str = ctx.get("job_id", str(uuid.uuid4()))
    job_try: int = ctx.get("job_try", 1)
    redis: Any = ctx.get("redis")
    settings = get_settings()

    task_kwargs = {
        "source_type": source_type,
        "source_path": source_path,
        "source_url": source_url,
        "title": title,
        "extra_metadata": extra_metadata,
    }

    logger.info(
        "ingest_task_started",
        job_id=job_id,
        attempt=job_try,
        source_type=source_type,
        source=(source_path or source_url),
    )

    t_total = time.perf_counter()

    try:
        # ── 1. Load ───────────────────────────────────────────────────────
        t = time.perf_counter()
        source = source_path or source_url
        if not source:
            raise ValueError("Either source_path or source_url must be provided.")

        loader = LoaderFactory.get(source_type)
        documents = await loader.load(source)

        if not documents:
            logger.warning("ingest_no_documents_loaded", job_id=job_id, source=source)
            return {"document_id": None, "chunk_count": 0}

        logger.debug("ingest_load_ok", job_id=job_id, doc_count=len(documents), ms=_ms(t))

        # ── 2. Chunk ──────────────────────────────────────────────────────
        t = time.perf_counter()
        embed_model = settings.embedding.model_name
        chunker = ChunkerFactory.get(embed_model)
        all_nodes: list[Any] = []
        for doc in documents:
            nodes = chunker.chunk(doc)
            all_nodes.extend(nodes)

        logger.debug("ingest_chunk_ok", job_id=job_id, node_count=len(all_nodes), ms=_ms(t))

        # ── 3. Metadata extraction ────────────────────────────────────────
        t = time.perf_counter()
        extractor = MetadataExtractor()
        all_nodes = await extractor.aextract(all_nodes)
        logger.debug("ingest_metadata_ok", job_id=job_id, ms=_ms(t))

        # ── 4. Embed ──────────────────────────────────────────────────────
        t = time.perf_counter()
        embedder = EmbedderFactory.get()
        texts = [node.get_content() for node in all_nodes]
        embeddings = await embedder.embed_texts(texts)
        logger.debug("ingest_embed_ok", job_id=job_id, count=len(embeddings), ms=_ms(t))

        # ── 5. Upsert document + chunks ───────────────────────────────────
        t = time.perf_counter()
        vector_store = VectorStore()
        first_doc = documents[0]
        doc_meta = first_doc.metadata or {}

        if extra_metadata:
            doc_meta.update(extra_metadata)
        if title:
            doc_meta["title"] = title

        document_id = await vector_store.upsert_document(
            source_path=source_path,
            source_url=source_url,
            content_hash=doc_meta.get("content_hash", str(uuid.uuid4())),
            metadata=doc_meta,
        )

        chunk_rows = _build_chunk_rows(all_nodes, embeddings, document_id, doc_meta)
        await vector_store.upsert_chunks(document_id, chunk_rows)

        chunk_count = len(chunk_rows)
        logger.debug("ingest_upsert_ok", job_id=job_id, chunks=chunk_count, ms=_ms(t))

        # ── 6. Rebuild BM25 index ─────────────────────────────────────────
        t = time.perf_counter()
        bm25 = BM25Store()
        session_factory = async_sessionmaker(_get_engine(), expire_on_commit=False)
        await bm25.rebuild_from_db(session_factory)
        logger.debug("ingest_bm25_ok", job_id=job_id, ms=_ms(t))

        # ── 7. Metrics ────────────────────────────────────────────────────
        METRICS.ingest_documents.inc()
        METRICS.ingest_chunks.inc(chunk_count)
        METRICS.ingest_duration.observe(time.perf_counter() - t_total)
        await refresh_size_gauges()

        logger.info(
            "ingest_task_complete",
            job_id=job_id,
            document_id=str(document_id),
            chunk_count=chunk_count,
            total_ms=_ms(t_total),
        )

        return {"document_id": str(document_id), "chunk_count": chunk_count}

    except Exception as exc:  # noqa: BLE001
        stage = _classify_stage(exc)
        METRICS.ingest_errors.labels(stage=stage).inc()

        logger.error(
            "ingest_task_failed",
            job_id=job_id,
            attempt=job_try,
            stage=stage,
            error=str(exc),
            exc_info=True,
        )

        if job_try < MAX_TRIES:
            delay = _RETRY_DELAYS.get(job_try, 160)
            logger.info(
                "ingest_task_retrying",
                job_id=job_id,
                next_attempt=job_try + 1,
                delay_seconds=delay,
            )
            raise Retry(defer=delay) from exc

        # All retries exhausted — push to DLQ
        if redis is not None:
            await _push_to_dlq(
                redis,
                job_id=job_id,
                function="ingest_document",
                kwargs=task_kwargs,
                error=str(exc),
            )

        # Return error payload so the caller can inspect job.result()
        return {"error": str(exc), "document_id": None, "chunk_count": 0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ms(start: float) -> float:
    """Milliseconds elapsed since ``start`` (perf_counter value).

    Args:
        start: Value from ``time.perf_counter()``.

    Returns:
        float: Elapsed milliseconds rounded to 2 decimal places.
    """
    return round((time.perf_counter() - start) * 1000, 2)


def _classify_stage(exc: Exception) -> str:
    """Map an exception to the pipeline stage name for metric labelling.

    Args:
        exc: The exception raised during ingestion.

    Returns:
        str: Stage name (``'load'``, ``'chunk'``, ``'embed'``, ``'upsert'``,
             ``'bm25'``, or ``'unknown'``).
    """
    msg = str(type(exc).__name__).lower() + " " + str(exc).lower()
    if "load" in msg or "parse" in msg or "fetch" in msg:
        return "load"
    if "chunk" in msg or "split" in msg:
        return "chunk"
    if "embed" in msg or "openai" in msg or "huggingface" in msg:
        return "embed"
    if "vector" in msg or "upsert" in msg or "sql" in msg or "asyncpg" in msg:
        return "upsert"
    if "bm25" in msg:
        return "bm25"
    return "unknown"


def _build_chunk_rows(
    nodes: list[Any],
    embeddings: list[list[float]],
    document_id: Any,
    doc_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Assemble chunk insert dicts from LlamaIndex nodes and embeddings.

    Args:
        nodes: LlamaIndex ``TextNode`` objects (post-chunking and metadata).
        embeddings: Embedding vectors aligned with ``nodes`` by index.
        document_id: UUID of the parent document row.
        doc_meta: Parent document metadata (propagated to chunks).

    Returns:
        list[dict]: One dict per chunk, ready for ``VectorStore.upsert_chunks``.
    """
    rows = []
    for i, (node, embedding) in enumerate(zip(nodes, embeddings)):
        node_meta: dict[str, Any] = dict(doc_meta)
        node_meta.update(node.metadata or {})
        node_meta["chunk_index"] = i

        rows.append(
            {
                "chunk_index": i,
                "content": node.get_content(),
                "embedding": embedding,
                "metadata": node_meta,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Worker lifecycle hooks
# ---------------------------------------------------------------------------


async def startup(ctx: dict[str, Any]) -> None:
    """Initialise shared resources when the worker process starts.

    Called once by ARQ before any tasks are dequeued.  Sets up logging,
    warms up the BM25 index from PostgreSQL if the Redis snapshot is stale,
    and logs the worker's startup banner.

    Args:
        ctx: ARQ worker context dict (we populate it with shared objects).
    """
    settings = get_settings()
    configure_logging(settings.log_format, settings.log_level)

    logger.info("worker_starting", environment=settings.environment)

    # Warm up BM25 index from PostgreSQL
    try:
        from kb_rag.storage.bm25_store import BM25Store

        engine = _get_engine()
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        bm25 = BM25Store()
        await bm25.rebuild_from_db(session_factory)
        logger.info("worker_bm25_ready")
    except Exception as exc:  # noqa: BLE001
        logger.warning("worker_bm25_warmup_failed", error=str(exc))

    # Store shared objects in context so tasks can reference them if needed
    ctx["settings"] = settings

    logger.info("worker_ready")


async def shutdown(ctx: dict[str, Any]) -> None:
    """Release resources when the worker process stops.

    Args:
        ctx: ARQ worker context dict.
    """
    logger.info("worker_stopping")


# ---------------------------------------------------------------------------
# ARQ WorkerSettings
# ---------------------------------------------------------------------------


class WorkerSettings:
    """ARQ worker configuration.

    ARQ reads this class by convention when the module is referenced via
    ``arq kb_rag.tasks.worker.WorkerSettings``.
    """

    functions = [ingest_document]
    on_startup = startup
    on_shutdown = shutdown

    # Maximum number of jobs to run concurrently in this worker process
    max_jobs: int = 10

    # Wall-clock timeout per job (seconds).  Ingestion of large PDFs can take
    # up to 5 minutes when LlamaParse is slow.
    job_timeout: int = 600

    # How long (seconds) to keep job results in Redis after completion
    keep_result: int = 86_400  # 24 hours

    # How long (seconds) to keep failed-job results
    keep_result_forever: bool = False

    # Retry settings are handled inside the task via Retry(defer=...)
    max_tries: int = MAX_TRIES

    @classmethod
    def get_redis_settings(cls) -> Any:
        """Return ARQ RedisSettings built from application config.

        Returns:
            arq.connections.RedisSettings: Configured Redis connection params.
        """
        from arq.connections import RedisSettings as ArqRedisSettings  # type: ignore[import]

        cfg = get_settings().redis.arq_settings
        return ArqRedisSettings(**{k: v for k, v in cfg.items() if v is not None})

    # Assign redis_settings as a class-level property ARQ reads at boot
    redis_settings = property(lambda self: WorkerSettings.get_redis_settings())


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the ARQ worker — invoked via ``kb-rag-worker`` console script."""
    import arq  # type: ignore[import]

    arq.run_worker(WorkerSettings)  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
