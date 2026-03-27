"""
Unit tests for kb_rag/tasks/worker.py.

All pipeline I/O (loaders, chunker, embedder, vector store, BM25) is mocked.
No real ARQ, Redis, or database calls are made.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.tasks.worker import (
    MAX_TRIES,
    _classify_stage,
    _build_chunk_rows,
    _ms,
    _push_to_dlq,
    ingest_document,
    startup,
    shutdown,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(job_id: str = "job-001", job_try: int = 1) -> dict[str, Any]:
    redis = AsyncMock()
    redis.rpush = AsyncMock()
    return {"job_id": job_id, "job_try": job_try, "redis": redis}


def _make_node(content: str = "chunk text", meta: dict | None = None) -> MagicMock:
    node = MagicMock()
    node.get_content.return_value = content
    node.metadata = meta or {}
    return node


def _make_document(meta: dict | None = None) -> MagicMock:
    doc = MagicMock()
    doc.metadata = meta or {"content_hash": "abc123", "source_type": "pdf"}
    return doc


# ---------------------------------------------------------------------------
# _ms helper
# ---------------------------------------------------------------------------


class TestMs:
    def test_returns_positive_float(self) -> None:
        import time
        start = time.perf_counter()
        result = _ms(start)
        assert result >= 0.0

    def test_returns_float(self) -> None:
        import time
        assert isinstance(_ms(time.perf_counter()), float)


# ---------------------------------------------------------------------------
# _classify_stage
# ---------------------------------------------------------------------------


class TestClassifyStage:
    def test_load_stage(self) -> None:
        assert _classify_stage(Exception("parse error in loader")) == "load"

    def test_embed_stage(self) -> None:
        assert _classify_stage(Exception("openai rate limit")) == "embed"

    def test_upsert_stage(self) -> None:
        assert _classify_stage(Exception("asyncpg connection refused")) == "upsert"

    def test_bm25_stage(self) -> None:
        assert _classify_stage(Exception("bm25 index rebuild failed")) == "bm25"

    def test_unknown_stage(self) -> None:
        assert _classify_stage(Exception("some random error")) == "unknown"


# ---------------------------------------------------------------------------
# _build_chunk_rows
# ---------------------------------------------------------------------------


class TestBuildChunkRows:
    def test_returns_one_row_per_node(self) -> None:
        nodes = [_make_node("text A"), _make_node("text B")]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]
        rows = _build_chunk_rows(nodes, embeddings, "doc-uuid", {})
        assert len(rows) == 2

    def test_chunk_index_sequential(self) -> None:
        nodes = [_make_node(), _make_node(), _make_node()]
        embeddings = [[0.0]] * 3
        rows = _build_chunk_rows(nodes, embeddings, "doc-uuid", {})
        assert [r["chunk_index"] for r in rows] == [0, 1, 2]

    def test_content_matches_node(self) -> None:
        nodes = [_make_node("unique content XYZ")]
        rows = _build_chunk_rows(nodes, [[0.1]], "doc-uuid", {})
        assert rows[0]["content"] == "unique content XYZ"

    def test_embedding_stored(self) -> None:
        nodes = [_make_node()]
        embedding = [0.1, 0.2, 0.3]
        rows = _build_chunk_rows(nodes, [embedding], "doc-uuid", {})
        assert rows[0]["embedding"] == embedding

    def test_doc_meta_propagated(self) -> None:
        nodes = [_make_node()]
        rows = _build_chunk_rows(nodes, [[0.0]], "doc-uuid", {"title": "My Doc"})
        assert rows[0]["metadata"]["title"] == "My Doc"

    def test_node_meta_merged(self) -> None:
        nodes = [_make_node(meta={"heading_path": "Section 1"})]
        rows = _build_chunk_rows(nodes, [[0.0]], "doc-uuid", {"title": "Doc"})
        assert rows[0]["metadata"]["heading_path"] == "Section 1"
        assert rows[0]["metadata"]["title"] == "Doc"


# ---------------------------------------------------------------------------
# _push_to_dlq
# ---------------------------------------------------------------------------


class TestPushToDlq:
    @pytest.mark.asyncio
    async def test_calls_rpush(self) -> None:
        redis = AsyncMock()
        redis.rpush = AsyncMock()

        await _push_to_dlq(
            redis,
            job_id="j1",
            function="ingest_document",
            kwargs={"source_type": "pdf"},
            error="DB down",
        )

        redis.rpush.assert_awaited_once()
        call_args = redis.rpush.call_args
        assert call_args[0][0] == "kb-rag:dlq"

    @pytest.mark.asyncio
    async def test_dlq_entry_is_valid_json(self) -> None:
        redis = AsyncMock()
        captured: list[str] = []

        async def _rpush(key, value):
            captured.append(value)

        redis.rpush = _rpush

        await _push_to_dlq(
            redis,
            job_id="j2",
            function="ingest_document",
            kwargs={"source_type": "web", "source_url": "https://example.com"},
            error="Timeout",
        )

        assert len(captured) == 1
        entry = json.loads(captured[0])
        assert entry["job_id"] == "j2"
        assert entry["error"] == "Timeout"
        assert "failed_at" in entry


# ---------------------------------------------------------------------------
# ingest_document — success path
# ---------------------------------------------------------------------------


class TestIngestDocumentSuccess:
    @pytest.mark.asyncio
    async def test_returns_document_id_and_chunk_count(self) -> None:
        import uuid

        ctx = _make_ctx()
        doc_id = uuid.uuid4()

        mock_loader = MagicMock(load=AsyncMock(return_value=[_make_document()]))
        mock_chunker = MagicMock(chunk=MagicMock(return_value=[_make_node(), _make_node()]))
        mock_extractor = MagicMock(aextract=AsyncMock(side_effect=lambda nodes: nodes))
        mock_embedder = MagicMock(
            embed_texts=AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
        )
        mock_vs = MagicMock(
            upsert_document=AsyncMock(return_value=doc_id),
            upsert_chunks=AsyncMock(),
        )
        mock_bm25 = MagicMock(rebuild_from_db=AsyncMock())

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.LoaderFactory") as mlf,
            patch("kb_rag.tasks.worker.ChunkerFactory") as mcf,
            patch("kb_rag.tasks.worker.MetadataExtractor", return_value=mock_extractor),
            patch("kb_rag.tasks.worker.EmbedderFactory") as mef,
            patch("kb_rag.tasks.worker.VectorStore", return_value=mock_vs),
            patch("kb_rag.tasks.worker.BM25Store", return_value=mock_bm25),
            patch("kb_rag.tasks.worker._get_engine"),
            patch("kb_rag.tasks.worker.async_sessionmaker"),
            patch("kb_rag.tasks.worker.refresh_size_gauges", new=AsyncMock()),
            patch("kb_rag.tasks.worker.METRICS") as mm,
        ):
            ms.return_value.embedding.model_name = "text-embedding-3-large"
            mlf.get.return_value = mock_loader
            mcf.get.return_value = mock_chunker
            mef.get.return_value = mock_embedder

            result = await ingest_document(
                ctx,
                source_type="pdf",
                source_path="/data/test.pdf",
            )

        assert result["document_id"] == str(doc_id)
        assert result["chunk_count"] == 2

    @pytest.mark.asyncio
    async def test_no_documents_returns_zero_chunks(self) -> None:
        ctx = _make_ctx()

        mock_loader = MagicMock(load=AsyncMock(return_value=[]))

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.LoaderFactory") as mlf,
            patch("kb_rag.tasks.worker.METRICS"),
        ):
            ms.return_value.embedding.model_name = "text-embedding-3-large"
            mlf.get.return_value = mock_loader

            result = await ingest_document(
                ctx,
                source_type="pdf",
                source_path="/data/empty.pdf",
            )

        assert result["chunk_count"] == 0
        assert result["document_id"] is None


# ---------------------------------------------------------------------------
# ingest_document — retry and DLQ paths
# ---------------------------------------------------------------------------


class TestIngestDocumentRetryAndDlq:
    @pytest.mark.asyncio
    async def test_first_failure_raises_retry(self) -> None:
        from arq.worker import Retry  # type: ignore[import]

        ctx = _make_ctx(job_try=1)
        mock_loader = MagicMock(load=AsyncMock(side_effect=RuntimeError("load failed")))

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.LoaderFactory") as mlf,
            patch("kb_rag.tasks.worker.METRICS"),
        ):
            ms.return_value.embedding.model_name = "text-embedding-3-large"
            mlf.get.return_value = mock_loader

            with pytest.raises(Retry):
                await ingest_document(ctx, source_type="pdf", source_path="/a.pdf")

    @pytest.mark.asyncio
    async def test_final_failure_writes_to_dlq(self) -> None:
        ctx = _make_ctx(job_try=MAX_TRIES)  # Last attempt
        mock_loader = MagicMock(load=AsyncMock(side_effect=RuntimeError("persistent error")))

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.LoaderFactory") as mlf,
            patch("kb_rag.tasks.worker.METRICS"),
            patch("kb_rag.tasks.worker._push_to_dlq", new=AsyncMock()) as mock_dlq,
        ):
            ms.return_value.embedding.model_name = "text-embedding-3-large"
            mlf.get.return_value = mock_loader

            result = await ingest_document(ctx, source_type="pdf", source_path="/a.pdf")

        # DLQ must have been called
        mock_dlq.assert_awaited_once()
        # Returns error payload instead of raising
        assert "error" in result
        assert result["document_id"] is None

    @pytest.mark.asyncio
    async def test_missing_source_returns_error_on_last_try(self) -> None:
        ctx = _make_ctx(job_try=MAX_TRIES)

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.LoaderFactory"),
            patch("kb_rag.tasks.worker.METRICS"),
            patch("kb_rag.tasks.worker._push_to_dlq", new=AsyncMock()),
        ):
            ms.return_value.embedding.model_name = "text-embedding-3-large"

            result = await ingest_document(
                ctx,
                source_type="pdf",
                source_path=None,
                source_url=None,
            )

        assert "error" in result


# ---------------------------------------------------------------------------
# startup / shutdown hooks
# ---------------------------------------------------------------------------


class TestWorkerHooks:
    @pytest.mark.asyncio
    async def test_startup_does_not_raise(self) -> None:
        ctx: dict = {}

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.configure_logging"),
            patch("kb_rag.tasks.worker.BM25Store") as mbm25,
            patch("kb_rag.tasks.worker._get_engine"),
            patch("kb_rag.tasks.worker.async_sessionmaker"),
        ):
            ms.return_value.log_format = "console"
            ms.return_value.log_level = "INFO"
            ms.return_value.environment = "test"

            mbm25.return_value.rebuild_from_db = AsyncMock()

            await startup(ctx)  # Must not raise

        assert "settings" in ctx

    @pytest.mark.asyncio
    async def test_startup_bm25_failure_is_non_fatal(self) -> None:
        ctx: dict = {}

        with (
            patch("kb_rag.tasks.worker.get_settings") as ms,
            patch("kb_rag.tasks.worker.configure_logging"),
            patch("kb_rag.tasks.worker.BM25Store") as mbm25,
            patch("kb_rag.tasks.worker._get_engine"),
            patch("kb_rag.tasks.worker.async_sessionmaker"),
        ):
            ms.return_value.log_format = "console"
            ms.return_value.log_level = "INFO"
            ms.return_value.environment = "test"

            mbm25.return_value.rebuild_from_db = AsyncMock(
                side_effect=RuntimeError("Redis down")
            )

            # Must not propagate the BM25 failure
            await startup(ctx)

    @pytest.mark.asyncio
    async def test_shutdown_does_not_raise(self) -> None:
        await shutdown({})
