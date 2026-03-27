"""
Unit tests for kb_rag/retrieval/context_window.py.

Vector store is mocked — no DB calls.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from kb_rag.retrieval.context_window import (
    ContextWindowExpander,
    _build_adjacent_context,
    _with_expanded_content,
)
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sr(
    content: str = "core text",
    chunk_index: int = 2,
    sentence_window: str | None = None,
) -> SearchResult:
    meta: dict = {"chunk_index": chunk_index}
    if sentence_window:
        meta["sentence_window"] = sentence_window
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata=meta,
        score=0.9,
        rank=1,
    )


def _make_chunk_orm(chunk_index: int, content: str) -> MagicMock:
    chunk = MagicMock()
    chunk.chunk_index = chunk_index
    chunk.content = content
    return chunk


# ---------------------------------------------------------------------------
# _with_expanded_content
# ---------------------------------------------------------------------------


class TestWithExpandedContent:
    def test_content_is_replaced(self) -> None:
        result = _sr("original")
        updated = _with_expanded_content(result, "expanded text")
        assert updated.content == "expanded text"

    def test_original_content_preserved_in_metadata(self) -> None:
        result = _sr("original text")
        updated = _with_expanded_content(result, "new context")
        assert updated.metadata["original_content"] == "original text"

    def test_existing_metadata_preserved(self) -> None:
        result = _sr()
        result = SearchResult(
            chunk_id=result.chunk_id,
            document_id=result.document_id,
            content=result.content,
            metadata={"source_type": "pdf", "chunk_index": 1},
            score=result.score,
            rank=result.rank,
        )
        updated = _with_expanded_content(result, "expanded")
        assert updated.metadata["source_type"] == "pdf"


# ---------------------------------------------------------------------------
# _build_adjacent_context
# ---------------------------------------------------------------------------


class TestBuildAdjacentContext:
    def test_prepends_before_chunk(self) -> None:
        before = _make_chunk_orm(chunk_index=1, content="Before text.")
        result = _build_adjacent_context("Core text.", core_index=2, adjacent_chunks=[before])
        assert result.startswith("Before text.")
        assert "Core text." in result

    def test_appends_after_chunk(self) -> None:
        after = _make_chunk_orm(chunk_index=3, content="After text.")
        result = _build_adjacent_context("Core text.", core_index=2, adjacent_chunks=[after])
        assert result.endswith("After text.")

    def test_both_sides_in_order(self) -> None:
        before = _make_chunk_orm(chunk_index=1, content="Before.")
        after = _make_chunk_orm(chunk_index=3, content="After.")
        result = _build_adjacent_context("Core.", core_index=2, adjacent_chunks=[before, after])
        assert result == "Before.\n\nCore.\n\nAfter."

    def test_no_adjacent_returns_core(self) -> None:
        result = _build_adjacent_context("Just core.", core_index=0, adjacent_chunks=[])
        assert result == "Just core."


# ---------------------------------------------------------------------------
# ContextWindowExpander.expand
# ---------------------------------------------------------------------------


class TestContextWindowExpander:
    @pytest.mark.asyncio
    async def test_expands_sentence_window_chunks(self) -> None:
        window = "Before sentence. Core sentence. After sentence."
        result = _sr(content="Core sentence.", sentence_window=window)

        mock_vs = MagicMock()
        expander = ContextWindowExpander(vector_store=mock_vs)

        with __import__("unittest.mock", fromlist=["patch"]).patch(
            "kb_rag.retrieval.context_window.get_settings"
        ) as ms:
            ms.return_value.retrieval.expand_adjacent_chunks = False
            expanded = await expander.expand([result])

        assert expanded[0].content == window
        assert expanded[0].metadata["original_content"] == "Core sentence."

    @pytest.mark.asyncio
    async def test_no_expansion_returns_original(self) -> None:
        result = _sr(content="Plain chunk with no window.")

        mock_vs = MagicMock()
        expander = ContextWindowExpander(vector_store=mock_vs)

        with __import__("unittest.mock", fromlist=["patch"]).patch(
            "kb_rag.retrieval.context_window.get_settings"
        ) as ms:
            ms.return_value.retrieval.expand_adjacent_chunks = False
            expanded = await expander.expand([result])

        assert expanded[0].content == "Plain chunk with no window."
        assert "original_content" not in expanded[0].metadata

    @pytest.mark.asyncio
    async def test_adjacent_expansion_when_flag_enabled(self) -> None:
        result = _sr(content="Core chunk.", chunk_index=2)

        before_chunk = _make_chunk_orm(chunk_index=1, content="Before chunk.")
        after_chunk = _make_chunk_orm(chunk_index=3, content="After chunk.")

        mock_vs = MagicMock()
        mock_vs.get_adjacent_chunks = AsyncMock(return_value=[before_chunk, after_chunk])
        expander = ContextWindowExpander(vector_store=mock_vs)

        with __import__("unittest.mock", fromlist=["patch"]).patch(
            "kb_rag.retrieval.context_window.get_settings"
        ) as ms:
            ms.return_value.retrieval.expand_adjacent_chunks = True
            expanded = await expander.expand([result])

        assert "Before chunk." in expanded[0].content
        assert "Core chunk." in expanded[0].content
        assert "After chunk." in expanded[0].content

    @pytest.mark.asyncio
    async def test_db_failure_on_adjacent_falls_back_to_original(self) -> None:
        result = _sr(content="Core chunk.", chunk_index=1)

        mock_vs = MagicMock()
        mock_vs.get_adjacent_chunks = AsyncMock(side_effect=RuntimeError("db error"))
        expander = ContextWindowExpander(vector_store=mock_vs)

        with __import__("unittest.mock", fromlist=["patch"]).patch(
            "kb_rag.retrieval.context_window.get_settings"
        ) as ms:
            ms.return_value.retrieval.expand_adjacent_chunks = True
            expanded = await expander.expand([result])

        # Must not raise; falls back to original content
        assert expanded[0].content == "Core chunk."

    @pytest.mark.asyncio
    async def test_empty_results_returns_empty(self) -> None:
        mock_vs = MagicMock()
        expander = ContextWindowExpander(vector_store=mock_vs)

        with __import__("unittest.mock", fromlist=["patch"]).patch(
            "kb_rag.retrieval.context_window.get_settings"
        ) as ms:
            ms.return_value.retrieval.expand_adjacent_chunks = False
            expanded = await expander.expand([])

        assert expanded == []
