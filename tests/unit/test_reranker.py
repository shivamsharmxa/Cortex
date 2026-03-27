"""
Unit tests for kb_rag/retrieval/reranker.py.

Cohere client and CrossEncoder are mocked.
"""

from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.retrieval.reranker import (
    CrossEncoderReranker,
    RerankerFactory,
    _rerank_cache_key,
)
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sr(content: str = "text", rank: int = 1, score: float = 0.8) -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata={},
        score=score,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


class TestRerankCacheKey:
    def test_key_includes_prefix(self) -> None:
        key = _rerank_cache_key("query", ["id1", "id2"])
        assert key.startswith("kb-rag:rerank:")

    def test_key_is_order_independent(self) -> None:
        k1 = _rerank_cache_key("q", ["a", "b", "c"])
        k2 = _rerank_cache_key("q", ["c", "a", "b"])
        assert k1 == k2

    def test_key_differs_by_query(self) -> None:
        k1 = _rerank_cache_key("query1", ["id1"])
        k2 = _rerank_cache_key("query2", ["id1"])
        assert k1 != k2

    def test_key_differs_by_chunk_ids(self) -> None:
        k1 = _rerank_cache_key("q", ["id1"])
        k2 = _rerank_cache_key("q", ["id2"])
        assert k1 != k2


# ---------------------------------------------------------------------------
# CrossEncoderReranker
# ---------------------------------------------------------------------------


class TestCrossEncoderReranker:
    @pytest.mark.asyncio
    async def test_reranks_results_by_score(self) -> None:
        import numpy as np

        reranker = CrossEncoderReranker("cross-encoder/test")
        mock_model = MagicMock()
        # Low score for first result, high for second — should be swapped
        mock_model.predict = MagicMock(return_value=np.array([0.2, 0.9]))
        reranker._model = mock_model

        results = [_sr("low relevance", rank=1), _sr("high relevance", rank=2)]
        reranked = await reranker._rerank_impl("query", results, top_n=2)

        assert reranked[0].content == "high relevance"
        assert reranked[1].content == "low relevance"

    @pytest.mark.asyncio
    async def test_top_n_limits_output(self) -> None:
        import numpy as np

        reranker = CrossEncoderReranker("model")
        mock_model = MagicMock()
        mock_model.predict = MagicMock(return_value=np.array([0.1, 0.5, 0.9]))
        reranker._model = mock_model

        results = [_sr(f"text {i}") for i in range(3)]
        reranked = await reranker._rerank_impl("q", results, top_n=2)

        assert len(reranked) == 2

    @pytest.mark.asyncio
    async def test_ranks_are_sequential_from_1(self) -> None:
        import numpy as np

        reranker = CrossEncoderReranker("model")
        mock_model = MagicMock()
        mock_model.predict = MagicMock(return_value=np.array([0.3, 0.7, 0.5]))
        reranker._model = mock_model

        results = [_sr(f"text {i}") for i in range(3)]
        reranked = await reranker._rerank_impl("q", results, top_n=3)

        assert [r.rank for r in reranked] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_scores_updated_from_cross_encoder(self) -> None:
        import numpy as np

        reranker = CrossEncoderReranker("model")
        mock_model = MagicMock()
        mock_model.predict = MagicMock(return_value=np.array([0.42]))
        reranker._model = mock_model

        results = [_sr("text")]
        reranked = await reranker._rerank_impl("q", results, top_n=1)

        assert abs(reranked[0].score - 0.42) < 1e-5


# ---------------------------------------------------------------------------
# Cache integration
# ---------------------------------------------------------------------------


class TestRerankerCache:
    @pytest.mark.asyncio
    async def test_cache_hit_returns_without_model_call(self) -> None:
        import numpy as np

        results = [_sr("text A"), _sr("text B")]
        chunk_ids = [str(r.chunk_id) for r in results]
        cache_payload = [[cid, 0.95] for cid in chunk_ids[:1]]

        redis = MagicMock()
        redis.get = AsyncMock(return_value=json.dumps(cache_payload).encode())
        redis.set = AsyncMock()

        reranker = CrossEncoderReranker("model")
        mock_model = MagicMock()
        mock_model.predict = MagicMock(return_value=np.array([0.1, 0.2]))
        reranker._model = mock_model

        await reranker.rerank("query", results, top_n=1, redis_client=redis)

        # Model must NOT be called if cache hit was valid
        mock_model.predict.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_miss_stores_result(self) -> None:
        import numpy as np

        results = [_sr("text")]
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)
        redis.set = AsyncMock()

        reranker = CrossEncoderReranker("model")
        mock_model = MagicMock()
        mock_model.predict = MagicMock(return_value=np.array([0.77]))
        reranker._model = mock_model

        await reranker.rerank("query", results, top_n=1, redis_client=redis)

        redis.set.assert_called_once()
        call_args = redis.set.call_args
        # TTL must be set
        assert call_args.kwargs.get("ex") == 10 * 60


# ---------------------------------------------------------------------------
# RerankerFactory
# ---------------------------------------------------------------------------


class TestRerankerFactory:
    def test_returns_cohere_when_key_set(self) -> None:
        from kb_rag.retrieval.reranker import CohereReranker

        with patch("kb_rag.retrieval.reranker.get_settings") as ms:
            ms.return_value.retrieval.cohere_api_key = "test-key"
            ms.return_value.retrieval.cohere_rerank_model = "rerank-english-v3.0"

            reranker = RerankerFactory.get()
            assert isinstance(reranker, CohereReranker)

    def test_returns_cross_encoder_when_no_cohere_key(self) -> None:
        with patch("kb_rag.retrieval.reranker.get_settings") as ms:
            ms.return_value.retrieval.cohere_api_key = None
            ms.return_value.retrieval.cross_encoder_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

            reranker = RerankerFactory.get()
            assert isinstance(reranker, CrossEncoderReranker)
