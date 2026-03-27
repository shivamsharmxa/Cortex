"""
Chunk metadata schema and LLM-powered metadata extraction.

ChunkMetadata
    Typed Pydantic model for all fields attached to every chunk. Validated
    at ingestion time so downstream components can rely on field presence.

MetadataExtractor
    Wraps LlamaIndex's MetadataExtractor pipeline with:
    - KeywordExtractor   → top-5 keywords per chunk (BM25 recall boost)
    - QuestionsAnsweredExtractor → 3 questions this chunk answers (query-side recall)

    Both extractors produce text stored in the chunk metadata dict, NOT as
    separate embeddings. This means they improve BM25 and keyword-filtered
    retrieval without inflating the vector index.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Typed metadata schema
# ---------------------------------------------------------------------------


class ChunkMetadata(BaseModel):
    """Typed metadata attached to every chunk node.

    All fields are optional at schema level to accommodate different source
    types (e.g. web pages have no page_number). Validators run on whatever
    is supplied.
    """

    # ── Source provenance ──────────────────────────────────────────────
    source_type: str = Field(description="Loader type: 'pdf', 'markdown', 'web', 'notion'")
    source_path: str | None = Field(default=None, description="Local filesystem path")
    source_url: str | None = Field(default=None, description="Remote URL")
    title: str | None = Field(default=None, description="Document title")
    author: str | None = Field(default=None, description="Document author")
    created_at: datetime | None = Field(default=None, description="Document creation timestamp")

    # ── Position within document ───────────────────────────────────────
    page_number: int | None = Field(default=None, ge=1, description="Page number (PDF only)")
    chunk_index: int = Field(default=0, ge=0, description="Zero-based chunk position in document")
    heading_path: str | None = Field(
        default=None,
        description="Breadcrumb of ancestor headings, e.g. 'Intro > Background > Method'",
    )

    # ── Content fingerprint ────────────────────────────────────────────
    content_hash: str | None = Field(
        default=None, description="SHA-256 hex digest of the parent document's raw bytes"
    )

    # ── LLM-extracted signals (populated by MetadataExtractor) ────────
    keywords: list[str] = Field(
        default_factory=list,
        description="Top-5 keywords extracted by KeywordExtractor",
    )
    questions_answered: list[str] = Field(
        default_factory=list,
        description="3 questions this chunk answers (QuestionsAnsweredExtractor)",
    )

    # ── Sentence-window context (SentenceWindowChunker only) ──────────
    sentence_window: str | None = Field(
        default=None,
        description=(
            "Surrounding sentence context stored for retrieval-time expansion. "
            "Not indexed in the vector store; fetched from metadata at query time."
        ),
    )

    # ── Parsing metadata ───────────────────────────────────────────────
    parser: str | None = Field(
        default=None, description="Parser used: 'llama_parse', 'unstructured', 'markdown', etc."
    )
    token_count: int = Field(default=0, ge=0, description="Approximate token count of chunk content")

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict suitable for storage in JSONB or LlamaIndex metadata.

        Returns:
            dict: All non-None fields serialised to JSON-compatible types.
        """
        return self.model_dump(mode="json", exclude_none=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChunkMetadata":
        """Deserialise from a metadata dict (e.g. loaded from DB JSONB column).

        Args:
            data: Raw metadata dictionary.

        Returns:
            ChunkMetadata: Validated metadata instance.
        """
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# LLM-powered metadata extractor
# ---------------------------------------------------------------------------


class MetadataExtractor:
    """Enriches chunk nodes with LLM-extracted keywords and questions.

    Uses LlamaIndex's MetadataExtractor pipeline. Both extractors call the
    configured LLM once per chunk, so extraction adds latency during ingestion
    but not at query time. Results are cached in chunk metadata for free at
    query time.

    Args:
        llm: LlamaIndex LLM instance. If None, the default LLM from
             LlamaIndex's global settings is used.
        num_keywords: Number of keywords to extract per chunk (default 5).
        num_questions: Number of questions to generate per chunk (default 3).
    """

    def __init__(
        self,
        llm: Any | None = None,
        num_keywords: int = 5,
        num_questions: int = 3,
    ) -> None:
        self._llm = llm
        self._num_keywords = num_keywords
        self._num_questions = num_questions
        self._pipeline: Any | None = None

    def _build_pipeline(self) -> Any:
        """Lazily build the LlamaIndex MetadataExtractor pipeline.

        Returns:
            MetadataExtractor: Configured LlamaIndex extractor pipeline.
        """
        from llama_index.core.extractors import (  # type: ignore[import]
            KeywordExtractor,
            MetadataExtractor as LlamaMetadataExtractor,
            QuestionsAnsweredExtractor,
        )

        kwargs: dict[str, Any] = {}
        if self._llm is not None:
            kwargs["llm"] = self._llm

        extractors = [
            KeywordExtractor(keywords=self._num_keywords, **kwargs),
            QuestionsAnsweredExtractor(questions=self._num_questions, **kwargs),
        ]
        return LlamaMetadataExtractor(extractors=extractors)

    async def aextract(self, nodes: list[Any]) -> list[Any]:
        """Asynchronously enrich a list of chunk nodes with LLM metadata.

        Keyword and question metadata are merged into each node's existing
        metadata dict under the keys ``excerpt_keywords`` and
        ``questions_this_excerpt_can_answer``.

        Args:
            nodes: List of LlamaIndex BaseNode objects to enrich.

        Returns:
            list: The same nodes with metadata fields populated in-place.
        """
        if not nodes:
            return nodes

        if self._pipeline is None:
            self._pipeline = self._build_pipeline()

        logger.info("metadata_extraction_start", node_count=len(nodes))

        enriched: list[Any] = await self._pipeline.aextract(nodes)

        logger.info("metadata_extraction_complete", node_count=len(enriched))
        return enriched

    def extract_sync(self, nodes: list[Any]) -> list[Any]:
        """Synchronous wrapper around aextract for use in non-async contexts.

        Args:
            nodes: List of LlamaIndex BaseNode objects to enrich.

        Returns:
            list: The same nodes with metadata populated.
        """
        import asyncio

        return asyncio.run(self.aextract(nodes))
