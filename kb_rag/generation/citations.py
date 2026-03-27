"""
Citation extraction and source mapping for kb-rag.

After the LLM generates an answer containing ``[SOURCE_N]`` markers, this
module:
1. Parses every ``[SOURCE_N]`` reference present in the answer text.
2. Maps each reference number back to the original chunk's metadata.
3. Returns a structured ``CitedResponse`` with a typed ``Citation`` list.

Why inline citations?
    Inline ``[SOURCE_N]`` markers let the UI highlight exactly which sentence
    comes from which source. They also make faithfulness checking easier —
    uncited claims are a strong signal for hallucination.

CitedResponse schema
--------------------
    answer          str             Full answer text with [SOURCE_N] markers
    citations       list[Citation]  One Citation per unique [SOURCE_N] reference
    source_nodes    list[SourceNode] The original chunks (for context display)
    cited_indices   set[int]        1-based indices that appear in the answer
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from kb_rag.storage.vector_store import SearchResult

logger = structlog.get_logger(__name__)

# Matches [SOURCE_1], [SOURCE_12], etc. — case-insensitive
_CITATION_RE = re.compile(r"\[SOURCE_(\d+)\]", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    """A single resolved citation linking an answer reference to its source.

    Attributes:
        ref_id: The numeric index N from ``[SOURCE_N]``.
        document_title: Title of the parent document.
        source_path: Local file path (if available).
        source_url: Remote URL (if available).
        page_number: Page number within the document (PDFs).
        heading_path: Breadcrumb heading path within the document.
        excerpt: First 200 characters of the chunk content.
        relevance_score: Retrieval/rerank score (0.0 – 1.0).
    """

    ref_id: int
    document_title: str | None
    source_path: str | None
    source_url: str | None
    page_number: int | None
    heading_path: str | None
    excerpt: str
    relevance_score: float


@dataclass
class SourceNode:
    """Compact representation of a retrieved chunk for the API response.

    Attributes:
        ref_id: 1-based index matching ``[SOURCE_N]`` in the answer.
        chunk_id: UUID of the chunk.
        document_id: UUID of the parent document.
        content: Full chunk content (possibly context-expanded).
        original_content: Original indexed content (pre-expansion).
        metadata: All chunk metadata fields.
        score: Final retrieval score.
    """

    ref_id: int
    chunk_id: str
    document_id: str
    content: str
    original_content: str
    metadata: dict[str, Any]
    score: float


@dataclass
class CitedResponse:
    """Complete API response with answer, citations, and source nodes.

    Attributes:
        answer: Full answer text with inline ``[SOURCE_N]`` markers.
        citations: Resolved citations for every reference in the answer.
        source_nodes: All retrieved chunks (cited and uncited).
        cited_indices: Set of 1-based indices that appear in the answer.
        uncited_source_ids: ref_ids of sources that were retrieved but
                            not referenced in the answer.
    """

    answer: str
    citations: list[Citation] = field(default_factory=list)
    source_nodes: list[SourceNode] = field(default_factory=list)
    cited_indices: set[int] = field(default_factory=set)
    uncited_source_ids: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Citation extractor
# ---------------------------------------------------------------------------


class CitationExtractor:
    """Parses [SOURCE_N] references and maps them to chunk metadata.

    Usage
    -----
        extractor = CitationExtractor()
        cited_response = extractor.extract(answer, context_nodes)
    """

    def extract(
        self,
        answer: str,
        context_nodes: list[SearchResult],
    ) -> CitedResponse:
        """Extract citations from the LLM answer and resolve them to sources.

        Args:
            answer: Raw LLM output containing ``[SOURCE_N]`` markers.
            context_nodes: The context chunks passed to the LLM, in the
                           same order they appeared in the prompt (1-indexed).

        Returns:
            CitedResponse: Structured response with resolved citations.
        """
        cited_indices = self._parse_cited_indices(answer)
        source_nodes = self._build_source_nodes(context_nodes)
        citations = self._build_citations(cited_indices, context_nodes)
        uncited = [n.ref_id for n in source_nodes if n.ref_id not in cited_indices]

        logger.info(
            "citations_extracted",
            total_sources=len(context_nodes),
            cited_count=len(cited_indices),
            uncited_count=len(uncited),
        )

        return CitedResponse(
            answer=answer,
            citations=citations,
            source_nodes=source_nodes,
            cited_indices=cited_indices,
            uncited_source_ids=uncited,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_cited_indices(answer: str) -> set[int]:
        """Extract all unique N values from ``[SOURCE_N]`` markers.

        Args:
            answer: LLM answer text.

        Returns:
            set[int]: Set of 1-based citation indices found in the answer.
        """
        return {int(m) for m in _CITATION_RE.findall(answer)}

    @staticmethod
    def _build_source_nodes(context_nodes: list[SearchResult]) -> list[SourceNode]:
        """Convert SearchResults to compact SourceNode objects.

        Args:
            context_nodes: Retrieved chunks (0-indexed list, 1-indexed in prompt).

        Returns:
            list[SourceNode]: One per chunk.
        """
        nodes: list[SourceNode] = []
        for i, node in enumerate(context_nodes, start=1):
            meta = node.metadata
            nodes.append(
                SourceNode(
                    ref_id=i,
                    chunk_id=str(node.chunk_id),
                    document_id=str(node.document_id),
                    content=node.content,
                    original_content=meta.get("original_content", node.content),
                    metadata=meta,
                    score=node.score,
                )
            )
        return nodes

    @staticmethod
    def _build_citations(
        cited_indices: set[int],
        context_nodes: list[SearchResult],
    ) -> list[Citation]:
        """Resolve cited reference numbers to Citation objects.

        Only indices that actually appear in the answer are included.
        Out-of-range indices (e.g. [SOURCE_99] when only 5 chunks exist)
        are silently skipped.

        Args:
            cited_indices: 1-based indices appearing in the answer.
            context_nodes: Retrieved chunks (0-indexed).

        Returns:
            list[Citation]: Sorted by ref_id ascending.
        """
        citations: list[Citation] = []
        for ref_id in sorted(cited_indices):
            node_idx = ref_id - 1
            if not (0 <= node_idx < len(context_nodes)):
                logger.warning(
                    "citation_out_of_range",
                    ref_id=ref_id,
                    context_size=len(context_nodes),
                )
                continue

            node = context_nodes[node_idx]
            meta = node.metadata
            excerpt = node.content[:200].rstrip() + ("…" if len(node.content) > 200 else "")

            citations.append(
                Citation(
                    ref_id=ref_id,
                    document_title=meta.get("title"),
                    source_path=meta.get("source_path"),
                    source_url=meta.get("source_url"),
                    page_number=meta.get("page_number"),
                    heading_path=meta.get("heading_path"),
                    excerpt=excerpt,
                    relevance_score=round(node.score, 4),
                )
            )

        return citations
