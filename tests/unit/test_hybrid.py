"""
Unit tests for kb_rag/retrieval/hybrid.py.

All I/O is mocked — no DB, Redis, or embedding API calls.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.retrieval.hybrid import HybridRetriever, RetrievalError
from kb_rag.storage.bm25_store import BM25Result
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_search_result(
    chunk_id: str | None = None,
    doc_id: str | None = None,
    content: str = "some content",
    score: float = 0.9,
    rank: int = 1,
) -> SearchResult:
    return SearchResult(
        chunk_id=uuid.UUID(chunk_id) if chunk_id else uuid.uuid4(),
        document_id=uuid.UUID(doc_id) if doc_id else uuid.uuid4(),
        content=content,
        metadata={"source_type": "pdf"},
        score=score,
        rank=rank,
    )


def _make_bm25_result(
    chunk_id: str,
    score: float = 1.0,
    rank: int = 1,
) -> BM25Result:
    return BM25Result(chunk_id=chunk_id, score=score, rank=rank)


def _make_retriever(
    dense_results: list[SearchResult] | None = None,
    sparse_results: list[BM25Result] | None = None,
) -> HybridRetriever:
    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)

    vector_store = MagicMock()
    vector_store.similarity_search = AsyncMock(return_value=dense_results or [])

    bm25_store = MagicMock()
    bm25_store.search = MagicMock(return_value=sparse_results or [])

    return HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHybridRetrieverRRF:
    """Tests for the RRF fusion logic."""

    @pytest.mark.asyncio
    async def test_dense_only_returns_results(self) -> None:
        results = [_make_search_result(rank=i + 1) for i in range(3)]
        retriever = _make_retriever(dense_results=results)

        with patch("kb_rag.retrieval.hybrid.get_settings") as ms:
            ms.return_value.retrieval.top_k_dense = 5
            ms.return_value.retrieval.top_k_sparse = 5
            ms.return_value.retrieval.rrf_k = 60

            final = await retriever.retrieve("test query")

        assert len(final) <= 5
        assert all(isinstance(r, SearchResult) for r in final)

    @pytest.mark.asyncio
    async def test_rrf_boosts_result_appearing_in_both_lists(self) -> None:
        shared_id = str(uuid.uuid4())

        dense = [
            _make_search_result(chunk_id=shared_id, rank=1),
            _make_search_result(rank=2),
            _make_search_result(rank=3),
        ]
        sparse = [
            _make_bm25_result(chunk_id=shared_id, rank=1),
        ]

        retriever = _make_retriever(dense_results=dense, sparse_results=sparse)

        with patch("kb_rag.retrieval.hybrid.get_settings") as ms:
            ms.return_value.retrieval.top_k_dense = 5
            ms.return_value.retrieval.top_k_sparse = 5
            ms.return_value.retrieval.rrf_k = 60

            final = await retriever.retrieve("test query")

        # The shared chunk must be ranked first (highest RRF score)
        assert str(final[0].chunk_id) == shared_id

    @pytest.mark.asyncio
    async def test_rrf_formula_is_correct(self) -> None:
        """Verify RRF score calculation: 1/(60+1) + 1/(60+1) ≈ 0.0328."""
        shared_id = str(uuid.uuid4())
        k = 60

        dense = [_make_search_result(chunk_id=shared_id, rank=1)]
        sparse = [_make_bm25_result(chunk_id=shared_id, rank=1)]

        retriever = _make_retriever(dense_results=dense, sparse_results=sparse)

        with patch("kb_rag.retrieval.hybrid.get_settings") as ms:
            ms.return_value.retrieval.top_k_dense = 5
            ms.return_value.retrieval.top_k_sparse = 5
            ms.return_value.retrieval.rrf_k = k

            final = await retriever.retrieve("query")

        expected_score = 1 / (k + 1) + 1 / (k + 1)
        assert abs(final[0].score - expected_score) < 1e-9

    @pytest.mark.asyncio
    async def test_result_ranks_are_sequential(self) -> None:
        dense = [_make_search_result(rank=i + 1) for i in range(5)]
        retriever = _make_retriever(dense_results=dense)

        with patch("kb_rag.retrieval.hybrid.get_settings") as ms:
            ms.return_value.retrieval.top_k_dense = 5
            ms.return_value.retrieval.top_k_sparse = 5
            ms.return_value.retrieval.rrf_k = 60

            final = await retriever.retrieve("query")

        ranks = [r.rank for r in final]
        assert ranks == list(range(1, len(final) + 1))

    @pytest.mark.asyncio
    async def test_raises_when_both_searches_fail(self) -> None:
        embedder = MagicMock()
        embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
        vector_store = MagicMock()
        vector_store.similarity_search = AsyncMock(side_effect=RuntimeError("db down"))
        bm25_store = MagicMock()
        bm25_store.search = MagicMock(side_effect=RuntimeError("bm25 down"))

        retriever = HybridRetriever(embedder, vector_store, bm25_store)

        with patch("kb_rag.retrieval.hybrid.get_settings") as ms:
            ms.return_value.retrieval.top_k_dense = 5
            ms.return_value.retrieval.top_k_sparse = 5
            ms.return_value.retrieval.rrf_k = 60

            with pytest.raises(RetrievalError):
                await retriever.retrieve("query")

    @pytest.mark.asyncio
    async def test_filters_passed_to_dense_search(self) -> None:
        dense = [_make_search_result()]
        retriever = _make_retriever(dense_results=dense)

        with patch("kb_rag.retrieval.hybrid.get_settings") as ms:
            ms.return_value.retrieval.top_k_dense = 5
            ms.return_value.retrieval.top_k_sparse = 5
            ms.return_value.retrieval.rrf_k = 60

            await retriever.retrieve("query", filters={"source_type": "pdf"})

        retriever._vector_store.similarity_search.assert_called_once()
        call_args = retriever._vector_store.similarity_search.call_args
        assert call_args.args[2] == {"source_type": "pdf"} or \
               call_args.kwargs.get("filters") == {"source_type": "pdf"}
