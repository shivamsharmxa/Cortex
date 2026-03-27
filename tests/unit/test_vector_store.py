"""
Unit tests for kb_rag/storage/vector_store.py.

SQLAlchemy async engine is mocked — no PostgreSQL required.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.storage.vector_store import (
    SearchResult,
    VectorStore,
    VectorStoreError,
)


def _make_chunk_dict(
    document_id: uuid.UUID | None = None,
    chunk_index: int = 0,
    embedding: list[float] | None = None,
) -> dict:
    return {
        "id": uuid.uuid4(),
        "document_id": document_id or uuid.uuid4(),
        "chunk_index": chunk_index,
        "content": f"Chunk content {chunk_index}",
        "token_count": 42,
        "embedding": embedding or [0.1] * 1536,
        "metadata": {"source_type": "pdf"},
    }


class TestSearchResult:
    def test_dataclass_fields(self) -> None:
        r = SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            content="text",
            metadata={"k": "v"},
            score=0.92,
            rank=1,
        )
        assert r.score == 0.92
        assert r.rank == 1
        assert r.content == "text"

    def test_default_rank_is_zero(self) -> None:
        r = SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            content="x",
            metadata={},
            score=0.5,
        )
        assert r.rank == 0


class TestVectorStoreUpsertChunks:
    @pytest.mark.asyncio
    async def test_upsert_returns_chunk_count(self) -> None:
        chunks = [_make_chunk_dict(chunk_index=i) for i in range(3)]

        with patch("kb_rag.storage.vector_store._session") as mock_session_ctx:
            mock_session = AsyncMock()
            mock_session.execute = AsyncMock(return_value=MagicMock())
            mock_session_ctx.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session_ctx.return_value.__aexit__ = AsyncMock(return_value=False)

            store = VectorStore()
            result = await store.upsert_chunks(chunks)

        assert result == 3

    @pytest.mark.asyncio
    async def test_upsert_empty_list_returns_zero(self) -> None:
        store = VectorStore()
        result = await store.upsert_chunks([])
        assert result == 0


class TestVectorStoreDocumentExists:
    @pytest.mark.asyncio
    async def test_returns_true_when_found(self) -> None:
        with patch("kb_rag.storage.vector_store._session") as mock_session_ctx:
            mock_session = AsyncMock()
            mock_result = MagicMock()
            mock_result.first.return_value = (uuid.uuid4(),)
            mock_session.execute = AsyncMock(return_value=mock_result)
            mock_session_ctx.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session_ctx.return_value.__aexit__ = AsyncMock(return_value=False)

            store = VectorStore()
            exists = await store.document_exists("abc123hash")

        assert exists is True

    @pytest.mark.asyncio
    async def test_returns_false_when_not_found(self) -> None:
        with patch("kb_rag.storage.vector_store._session") as mock_session_ctx:
            mock_session = AsyncMock()
            mock_result = MagicMock()
            mock_result.first.return_value = None
            mock_session.execute = AsyncMock(return_value=mock_result)
            mock_session_ctx.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session_ctx.return_value.__aexit__ = AsyncMock(return_value=False)

            store = VectorStore()
            exists = await store.document_exists("nonexistent_hash")

        assert exists is False
