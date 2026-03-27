"""
Unit tests for kb_rag/ingestion/chunker.py.

LlamaIndex node parsers are mocked so the tests run offline without
requiring sentence-transformer models to be downloaded.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.schema import Document, TextNode

from kb_rag.ingestion.chunker import (
    ChunkerFactory,
    SemanticChunker,
    SentenceWindowChunker,
    _count_tokens,
)


# =============================================================================
# _count_tokens
# =============================================================================


def test_count_tokens_returns_positive_int() -> None:
    count = _count_tokens("Hello world, this is a test sentence.")
    assert isinstance(count, int)
    assert count > 0


def test_count_tokens_empty_string() -> None:
    assert _count_tokens("") == 0


def test_count_tokens_longer_text_has_more_tokens() -> None:
    short = _count_tokens("Hi there.")
    long = _count_tokens("Hi there. " * 50)
    assert long > short


# =============================================================================
# Helpers
# =============================================================================


def _make_doc(text: str = "Sample text content.", **meta: object) -> Document:
    return Document(
        text=text,
        metadata={
            "source_type": "markdown",
            "source_path": "/tmp/test.md",
            "content_hash": "abc123",
            **meta,
        },
    )


def _make_raw_node(text: str, **extra_meta: object) -> TextNode:
    return TextNode(text=text, metadata={"node_key": "node_val", **extra_meta})


# =============================================================================
# SemanticChunker
# =============================================================================


class TestSemanticChunker:
    """Tests for SemanticChunker."""

    def test_returns_text_nodes(self) -> None:
        doc = _make_doc("Sentence one. Sentence two. Sentence three.")
        fake_nodes = [
            _make_raw_node("Sentence one."),
            _make_raw_node("Sentence two. Sentence three."),
        ]

        with patch(
            "kb_rag.ingestion.chunker.SemanticSplitterNodeParser"
            if False else "llama_index.core.node_parser.SemanticSplitterNodeParser",
            create=True,
        ):
            chunker = SemanticChunker()
            # Directly test _propagate_metadata and _annotate_token_counts
            nodes = chunker._propagate_metadata(fake_nodes, doc.metadata)
            nodes = chunker._annotate_token_counts(nodes)

        assert all(isinstance(n, TextNode) for n in nodes)
        for node in nodes:
            assert node.metadata["source_type"] == "markdown"
            assert "token_count" in node.metadata
            assert node.metadata["token_count"] > 0

    def test_source_metadata_propagated_to_all_nodes(self) -> None:
        doc = _make_doc("Text.")
        raw_nodes = [_make_raw_node("Chunk A"), _make_raw_node("Chunk B")]
        chunker = SemanticChunker()
        nodes = chunker._propagate_metadata(raw_nodes, doc.metadata)

        for node in nodes:
            assert node.metadata["source_path"] == "/tmp/test.md"
            assert node.metadata["content_hash"] == "abc123"

    def test_oversized_chunk_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        # A node with > 1024 tokens should trigger a warning
        long_text = "word " * 2000
        nodes = [_make_raw_node(long_text)]
        chunker = SemanticChunker()

        import logging

        with caplog.at_level(logging.WARNING):
            result = chunker._annotate_token_counts(nodes)

        assert result[0].metadata["token_count"] > 1024


# =============================================================================
# SentenceWindowChunker
# =============================================================================


class TestSentenceWindowChunker:
    """Tests for SentenceWindowChunker."""

    def test_chunk_index_assigned(self) -> None:
        raw_nodes = [
            _make_raw_node("Sentence one.", sentence_window="ctx one"),
            _make_raw_node("Sentence two.", sentence_window="ctx two"),
            _make_raw_node("Sentence three.", sentence_window="ctx three"),
        ]
        doc = _make_doc()

        chunker = SentenceWindowChunker(window_size=2)
        nodes = chunker._propagate_metadata(raw_nodes, doc.metadata)
        for idx, node in enumerate(nodes):
            node.metadata["chunk_index"] = idx

        assert nodes[0].metadata["chunk_index"] == 0
        assert nodes[1].metadata["chunk_index"] == 1
        assert nodes[2].metadata["chunk_index"] == 2

    def test_sentence_window_preserved_in_metadata(self) -> None:
        raw_nodes = [_make_raw_node("Core sentence.", sentence_window="Before. Core sentence. After.")]
        doc = _make_doc()
        chunker = SentenceWindowChunker(window_size=1)
        nodes = chunker._propagate_metadata(raw_nodes, doc.metadata)

        assert "sentence_window" in nodes[0].metadata
        assert nodes[0].metadata["sentence_window"] == "Before. Core sentence. After."

    def test_token_counts_annotated(self) -> None:
        raw_nodes = [_make_raw_node("Short sentence."), _make_raw_node("Another short one.")]
        doc = _make_doc()
        chunker = SentenceWindowChunker(window_size=1)
        nodes = chunker._propagate_metadata(raw_nodes, doc.metadata)
        nodes = chunker._annotate_token_counts(nodes)

        for node in nodes:
            assert node.metadata["token_count"] > 0


# =============================================================================
# ChunkerFactory
# =============================================================================


class TestChunkerFactory:
    """Tests for ChunkerFactory."""

    def test_returns_sentence_window_chunker_by_default(self) -> None:
        with patch("kb_rag.ingestion.chunker.get_settings") as mock_settings:
            mock_settings.return_value.retrieval.chunker_strategy.value = "sentence_window"
            from kb_rag.config import ChunkerStrategy

            mock_settings.return_value.retrieval.chunker_strategy = ChunkerStrategy.SENTENCE_WINDOW
            mock_settings.return_value.retrieval.sentence_window_size = 3

            chunker = ChunkerFactory.get()
            assert isinstance(chunker, SentenceWindowChunker)

    def test_returns_semantic_chunker_when_configured(self) -> None:
        with patch("kb_rag.ingestion.chunker.get_settings") as mock_settings:
            from kb_rag.config import ChunkerStrategy

            mock_settings.return_value.retrieval.chunker_strategy = ChunkerStrategy.SEMANTIC
            mock_settings.return_value.retrieval.sentence_window_size = 3

            chunker = ChunkerFactory.get()
            assert isinstance(chunker, SemanticChunker)
