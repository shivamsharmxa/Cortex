"""
Unit tests for kb_rag/generation/citations.py.

No external dependencies — pure unit tests.
"""

from __future__ import annotations

import uuid

import pytest

from kb_rag.generation.citations import (
    CitationExtractor,
    CitedResponse,
    SourceNode,
)
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sr(
    content: str = "Chunk content.",
    score: float = 0.85,
    title: str | None = "Doc Title",
    source_path: str | None = "/docs/file.pdf",
    source_url: str | None = None,
    page_number: int | None = 1,
    heading_path: str | None = "Section > Subsection",
) -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata={
            "title": title,
            "source_path": source_path,
            "source_url": source_url,
            "page_number": page_number,
            "heading_path": heading_path,
            "original_content": content,
        },
        score=score,
        rank=1,
    )


# ---------------------------------------------------------------------------
# CitationExtractor.extract
# ---------------------------------------------------------------------------


class TestCitationExtractorExtract:
    def test_returns_cited_response(self) -> None:
        extractor = CitationExtractor()
        result = extractor.extract("Some answer [SOURCE_1].", [_sr()])
        assert isinstance(result, CitedResponse)

    def test_parses_single_citation(self) -> None:
        extractor = CitationExtractor()
        result = extractor.extract("Answer [SOURCE_1].", [_sr()])
        assert 1 in result.cited_indices

    def test_parses_multiple_citations(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr("A"), _sr("B"), _sr("C")]
        result = extractor.extract("See [SOURCE_1] and [SOURCE_3].", nodes)
        assert result.cited_indices == {1, 3}

    def test_uncited_sources_identified(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr("A"), _sr("B"), _sr("C")]
        result = extractor.extract("Only [SOURCE_2] is cited.", nodes)
        assert 1 in result.uncited_source_ids
        assert 3 in result.uncited_source_ids
        assert 2 not in result.uncited_source_ids

    def test_no_citations_all_sources_uncited(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr("A"), _sr("B")]
        result = extractor.extract("Plain answer with no citations.", nodes)
        assert result.cited_indices == set()
        assert set(result.uncited_source_ids) == {1, 2}

    def test_answer_preserved_in_response(self) -> None:
        extractor = CitationExtractor()
        answer = "The answer is 42 [SOURCE_1]."
        result = extractor.extract(answer, [_sr()])
        assert result.answer == answer

    def test_source_nodes_count_matches_context(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr(), _sr(), _sr()]
        result = extractor.extract("Answer [SOURCE_2].", nodes)
        assert len(result.source_nodes) == 3

    def test_source_nodes_ref_ids_sequential(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr("A"), _sr("B"), _sr("C")]
        result = extractor.extract("Answer.", nodes)
        ref_ids = [n.ref_id for n in result.source_nodes]
        assert ref_ids == [1, 2, 3]

    def test_citation_metadata_populated(self) -> None:
        extractor = CitationExtractor()
        node = _sr(content="Important info.", title="My Doc", source_path="/my/doc.pdf")
        result = extractor.extract("Answer [SOURCE_1].", [node])
        citation = result.citations[0]
        assert citation.document_title == "My Doc"
        assert citation.source_path == "/my/doc.pdf"
        assert citation.ref_id == 1

    def test_excerpt_truncated_at_200_chars(self) -> None:
        long_content = "A" * 300
        extractor = CitationExtractor()
        result = extractor.extract("Answer [SOURCE_1].", [_sr(content=long_content)])
        assert len(result.citations[0].excerpt) <= 204  # 200 + "…"
        assert result.citations[0].excerpt.endswith("…")

    def test_excerpt_not_truncated_for_short_content(self) -> None:
        short = "Short content."
        extractor = CitationExtractor()
        result = extractor.extract("Answer [SOURCE_1].", [_sr(content=short)])
        assert result.citations[0].excerpt == short

    def test_out_of_range_citation_skipped(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr()]
        # [SOURCE_99] doesn't exist
        result = extractor.extract("Answer [SOURCE_99].", nodes)
        assert len(result.citations) == 0
        assert 99 in result.cited_indices  # parsed but not resolved

    def test_duplicate_citations_resolved_once(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr("A")]
        result = extractor.extract("[SOURCE_1] and again [SOURCE_1].", nodes)
        assert len(result.citations) == 1

    def test_case_insensitive_source_marker(self) -> None:
        extractor = CitationExtractor()
        nodes = [_sr("A")]
        # [source_1] lowercase should still be parsed
        result = extractor.extract("See [source_1].", nodes)
        assert 1 in result.cited_indices

    def test_relevance_score_rounded(self) -> None:
        extractor = CitationExtractor()
        node = _sr(score=0.876543)
        result = extractor.extract("Answer [SOURCE_1].", [node])
        assert result.citations[0].relevance_score == round(0.876543, 4)


# ---------------------------------------------------------------------------
# SourceNode construction
# ---------------------------------------------------------------------------


class TestSourceNodeConstruction:
    def test_source_node_has_original_content(self) -> None:
        extractor = CitationExtractor()
        node = _sr(content="Current content.")
        # original_content is in metadata
        result = extractor.extract("Answer.", [node])
        sn = result.source_nodes[0]
        assert isinstance(sn, SourceNode)
        assert sn.original_content == "Current content."

    def test_source_node_chunk_id_is_string(self) -> None:
        extractor = CitationExtractor()
        result = extractor.extract("Answer.", [_sr()])
        assert isinstance(result.source_nodes[0].chunk_id, str)

    def test_source_node_score_preserved(self) -> None:
        extractor = CitationExtractor()
        node = _sr(score=0.75)
        result = extractor.extract("Answer.", [node])
        assert result.source_nodes[0].score == 0.75
