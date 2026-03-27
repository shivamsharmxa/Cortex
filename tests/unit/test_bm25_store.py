"""
Unit tests for kb_rag/storage/bm25_store.py.

Redis is mocked. BM25 index operations run entirely in memory.
"""

from __future__ import annotations

import pickle
from unittest.mock import AsyncMock, MagicMock

import pytest

from kb_rag.storage.bm25_store import BM25Store, BM25Result, _Tokenizer


# =============================================================================
# Tokenizer
# =============================================================================


class TestTokenizer:
    def test_lowercases_text(self) -> None:
        tokens = _Tokenizer.tokenize("Hello World")
        assert all(t == t.lower() for t in tokens)

    def test_removes_stopwords(self) -> None:
        tokens = _Tokenizer.tokenize("the cat sat on the mat")
        # "the" and "on" are stopwords
        assert "the" not in tokens
        assert "on" not in tokens

    def test_stems_words(self) -> None:
        tokens = _Tokenizer.tokenize("running runs runner")
        # PorterStemmer reduces all three to "run"
        assert len(set(tokens)) == 1

    def test_empty_string_returns_empty(self) -> None:
        assert _Tokenizer.tokenize("") == []

    def test_non_alpha_tokens_removed(self) -> None:
        tokens = _Tokenizer.tokenize("hello 123 world!")
        assert all(t.isalpha() for t in tokens)


# =============================================================================
# BM25Store.load
# =============================================================================


class TestBM25StoreLoad:
    @pytest.mark.asyncio
    async def test_loads_index_from_redis(self) -> None:
        from rank_bm25 import BM25Okapi

        corpus = [["hello", "world"], ["foo", "bar"]]
        index = BM25Okapi(corpus)
        index.corpus = corpus
        chunk_ids = ["id-1", "id-2"]

        redis = MagicMock()
        redis.get = AsyncMock(return_value=pickle.dumps((index, chunk_ids)))

        store = BM25Store(redis_client=redis)
        await store.load()

        assert store.doc_count == 2
        assert store._chunk_ids == chunk_ids

    @pytest.mark.asyncio
    async def test_starts_empty_when_redis_key_absent(self) -> None:
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)

        store = BM25Store(redis_client=redis)
        await store.load()

        assert store.doc_count == 0


# =============================================================================
# BM25Store.add_chunks
# =============================================================================


class TestBM25StoreAddChunks:
    @pytest.mark.asyncio
    async def test_add_chunks_builds_index(self) -> None:
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)
        redis.set = AsyncMock()

        store = BM25Store(redis_client=redis)
        await store.load()

        chunks = [
            {"id": "uuid-1", "content": "machine learning algorithms"},
            {"id": "uuid-2", "content": "natural language processing transformers"},
        ]
        await store.add_chunks(chunks)

        assert store.doc_count == 2
        redis.set.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_chunks_accumulates(self) -> None:
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)
        redis.set = AsyncMock()

        store = BM25Store(redis_client=redis)
        await store.load()

        await store.add_chunks([{"id": "id-1", "content": "first document text"}])
        await store.add_chunks([{"id": "id-2", "content": "second document text"}])

        assert store.doc_count == 2


# =============================================================================
# BM25Store.search
# =============================================================================


class TestBM25StoreSearch:
    @pytest.mark.asyncio
    async def test_search_returns_relevant_result_first(self) -> None:
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)
        redis.set = AsyncMock()

        store = BM25Store(redis_client=redis)
        await store.load()

        await store.add_chunks([
            {"id": "chunk-ml", "content": "machine learning neural network deep learning"},
            {"id": "chunk-cooking", "content": "pasta recipe tomato sauce italian"},
        ])

        results = store.search("machine learning neural networks", top_k=2)

        assert len(results) > 0
        assert results[0].chunk_id == "chunk-ml"

    def test_search_empty_index_returns_empty(self) -> None:
        redis = MagicMock()
        store = BM25Store(redis_client=redis)
        results = store.search("any query", top_k=5)
        assert results == []

    def test_search_stopword_only_query_returns_empty(self) -> None:
        from rank_bm25 import BM25Okapi

        redis = MagicMock()
        store = BM25Store(redis_client=redis)
        corpus = [["machine", "learn"]]
        store._index = BM25Okapi(corpus)
        store._index.corpus = corpus
        store._chunk_ids = ["id-1"]

        # "the" and "is" are stopwords — tokeniser returns []
        results = store.search("the is", top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_search_result_ranks_are_sequential(self) -> None:
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)
        redis.set = AsyncMock()
        store = BM25Store(redis_client=redis)
        await store.load()

        await store.add_chunks([
            {"id": f"id-{i}", "content": f"document about topic {i} machine learning"}
            for i in range(5)
        ])
        results = store.search("machine learning", top_k=5)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))
