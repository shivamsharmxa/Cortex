"""
Unit tests for kb_rag/ingestion/metadata.py.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from kb_rag.ingestion.metadata import ChunkMetadata


class TestChunkMetadata:
    """Tests for the ChunkMetadata Pydantic schema."""

    def test_minimal_valid_instance(self) -> None:
        """Only source_type is truly required for a valid instance."""
        meta = ChunkMetadata(source_type="pdf")
        assert meta.source_type == "pdf"
        assert meta.keywords == []
        assert meta.questions_answered == []

    def test_full_instance_round_trips(self) -> None:
        """to_dict() → from_dict() must produce an equivalent instance."""
        now = datetime(2024, 6, 1, 12, 0, 0)
        meta = ChunkMetadata(
            source_type="markdown",
            source_path="/docs/report.md",
            title="Q2 Report",
            author="Alice",
            created_at=now,
            page_number=None,
            chunk_index=3,
            heading_path="Intro > Method",
            content_hash="a" * 64,
            keywords=["revenue", "forecast", "Q2"],
            questions_answered=["What is the Q2 forecast?"],
            sentence_window="Previous sentence. Core sentence. Next sentence.",
            parser="unstructured",
            token_count=128,
        )

        data = meta.to_dict()
        restored = ChunkMetadata.from_dict(data)

        assert restored.source_type == meta.source_type
        assert restored.title == meta.title
        assert restored.keywords == meta.keywords
        assert restored.token_count == meta.token_count
        assert restored.heading_path == meta.heading_path

    def test_page_number_must_be_positive(self) -> None:
        with pytest.raises(Exception):
            ChunkMetadata(source_type="pdf", page_number=0)

    def test_chunk_index_must_be_non_negative(self) -> None:
        with pytest.raises(Exception):
            ChunkMetadata(source_type="pdf", chunk_index=-1)

    def test_to_dict_returns_serialisable_types(self) -> None:
        """to_dict() must return only JSON-compatible types."""
        meta = ChunkMetadata(
            source_type="web",
            created_at=datetime(2024, 1, 1),
        )
        data = meta.to_dict()
        import json

        # Should not raise
        json.dumps(data)

    def test_none_fields_present_in_dict(self) -> None:
        """to_dict() should include None fields (exclude_none=False) for DB storage."""
        meta = ChunkMetadata(source_type="notion")
        data = meta.to_dict()
        assert "source_path" in data
        assert "title" in data

    def test_from_dict_ignores_extra_keys(self) -> None:
        """from_dict must not raise on unknown keys (graceful forward compat)."""
        data = {
            "source_type": "pdf",
            "unknown_future_field": "some_value",
        }
        # Pydantic v2 by default ignores extra fields
        meta = ChunkMetadata.from_dict(data)
        assert meta.source_type == "pdf"
