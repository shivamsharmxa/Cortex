"""
Unit tests for kb_rag/api/schemas.py.

Validates request/response schema shapes, default values, and field
constraints without any HTTP layer or database calls.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kb_rag.api.schemas import (
    CitationOut,
    DeleteResponse,
    DocumentListResponse,
    DocumentOut,
    ErrorDetail,
    GuardrailResultOut,
    IngestRequest,
    IngestResponse,
    JobStatus,
    JobStatusResponse,
    QueryRequest,
    QueryResponse,
    SourceNodeOut,
    SourceType,
)


# ---------------------------------------------------------------------------
# IngestRequest
# ---------------------------------------------------------------------------


class TestIngestRequest:
    def test_pdf_with_path(self) -> None:
        req = IngestRequest(source_type=SourceType.PDF, source_path="/data/file.pdf")
        assert req.source_type == SourceType.PDF
        assert req.source_path == "/data/file.pdf"

    def test_web_with_url(self) -> None:
        req = IngestRequest(source_type=SourceType.WEB, source_url="https://example.com")
        assert req.source_url == "https://example.com"

    def test_metadata_defaults_to_empty_dict(self) -> None:
        req = IngestRequest(source_type=SourceType.MARKDOWN, source_path="/a.md")
        assert req.metadata == {}

    def test_title_is_optional(self) -> None:
        req = IngestRequest(source_type=SourceType.PDF, source_path="/a.pdf")
        assert req.title is None

    def test_invalid_source_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            IngestRequest(source_type="csv", source_path="/a.csv")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# IngestResponse
# ---------------------------------------------------------------------------


class TestIngestResponse:
    def test_round_trip(self) -> None:
        resp = IngestResponse(
            job_id="abc-123",
            status=JobStatus.PENDING,
            message="Job queued.",
        )
        assert resp.job_id == "abc-123"
        assert resp.status == JobStatus.PENDING


# ---------------------------------------------------------------------------
# JobStatusResponse
# ---------------------------------------------------------------------------


class TestJobStatusResponse:
    def test_defaults_none(self) -> None:
        resp = JobStatusResponse(job_id="j1", status=JobStatus.RUNNING)
        assert resp.document_id is None
        assert resp.error is None
        assert resp.chunk_count is None

    def test_failed_status_with_error(self) -> None:
        resp = JobStatusResponse(
            job_id="j2",
            status=JobStatus.FAILED,
            error="Parsing failed.",
        )
        assert resp.status == JobStatus.FAILED
        assert resp.error == "Parsing failed."


# ---------------------------------------------------------------------------
# QueryRequest
# ---------------------------------------------------------------------------


class TestQueryRequest:
    def test_minimal_valid_request(self) -> None:
        req = QueryRequest(query="What is the capital of France?")
        assert req.query == "What is the capital of France?"
        assert req.filters is None
        assert req.top_k is None
        assert req.run_guardrails is True

    def test_empty_query_raises(self) -> None:
        with pytest.raises(ValidationError):
            QueryRequest(query="")

    def test_query_too_long_raises(self) -> None:
        with pytest.raises(ValidationError):
            QueryRequest(query="A" * 2001)

    def test_top_k_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            QueryRequest(query="Q?", top_k=0)

    def test_top_k_max(self) -> None:
        req = QueryRequest(query="Q?", top_k=50)
        assert req.top_k == 50

    def test_top_k_exceeds_max_raises(self) -> None:
        with pytest.raises(ValidationError):
            QueryRequest(query="Q?", top_k=51)

    def test_filters_accepted(self) -> None:
        req = QueryRequest(query="Q?", filters={"source_type": "pdf"})
        assert req.filters == {"source_type": "pdf"}


# ---------------------------------------------------------------------------
# CitationOut
# ---------------------------------------------------------------------------


class TestCitationOut:
    def test_all_optional_fields_none(self) -> None:
        c = CitationOut(
            ref_id=1,
            document_title=None,
            source_path=None,
            source_url=None,
            page_number=None,
            heading_path=None,
            excerpt="Short excerpt.",
            relevance_score=0.9,
        )
        assert c.ref_id == 1
        assert c.document_title is None

    def test_relevance_score_stored(self) -> None:
        c = CitationOut(
            ref_id=2,
            excerpt="Text.",
            relevance_score=0.7543,
            document_title=None,
            source_path=None,
            source_url=None,
            page_number=None,
            heading_path=None,
        )
        assert c.relevance_score == 0.7543


# ---------------------------------------------------------------------------
# GuardrailResultOut
# ---------------------------------------------------------------------------


class TestGuardrailResultOut:
    def test_default_unsupported_claims_empty(self) -> None:
        g = GuardrailResultOut(
            passed=True,
            faithfulness_score=1.0,
            triggered=False,
            fast_check_triggered=False,
            llm_check_triggered=False,
            disclaimer_prepended=False,
        )
        assert g.unsupported_claims == []

    def test_failed_guardrail(self) -> None:
        g = GuardrailResultOut(
            passed=False,
            faithfulness_score=0.3,
            triggered=True,
            fast_check_triggered=True,
            llm_check_triggered=True,
            disclaimer_prepended=True,
            unsupported_claims=["Bad claim"],
        )
        assert g.passed is False
        assert len(g.unsupported_claims) == 1


# ---------------------------------------------------------------------------
# QueryResponse
# ---------------------------------------------------------------------------


class TestQueryResponse:
    def test_minimal_response(self) -> None:
        resp = QueryResponse(
            query_id="q1",
            answer="The answer is 42.",
        )
        assert resp.query_id == "q1"
        assert resp.answer == "The answer is 42."
        assert resp.citations == []
        assert resp.source_nodes == []
        assert resp.guardrail is None
        assert resp.latency_ms == {}


# ---------------------------------------------------------------------------
# DocumentOut / DocumentListResponse
# ---------------------------------------------------------------------------


class TestDocumentOut:
    def test_defaults(self) -> None:
        doc = DocumentOut(document_id="d1")
        assert doc.chunk_count == 0
        assert doc.title is None


class TestDocumentListResponse:
    def test_pagination_fields(self) -> None:
        resp = DocumentListResponse(documents=[], total=100, offset=20, limit=10)
        assert resp.total == 100
        assert resp.offset == 20
        assert resp.limit == 10


# ---------------------------------------------------------------------------
# DeleteResponse
# ---------------------------------------------------------------------------


class TestDeleteResponse:
    def test_fields(self) -> None:
        resp = DeleteResponse(
            document_id="d1",
            chunks_deleted=42,
            message="Deleted.",
        )
        assert resp.chunks_deleted == 42


# ---------------------------------------------------------------------------
# ErrorDetail
# ---------------------------------------------------------------------------


class TestErrorDetail:
    def test_minimal(self) -> None:
        err = ErrorDetail(error="not_found", message="Resource not found.")
        assert err.error == "not_found"
        assert err.request_id is None
        assert err.detail is None

    def test_with_request_id(self) -> None:
        err = ErrorDetail(
            error="validation_error",
            message="Bad input.",
            request_id="req-123",
            detail=[{"loc": ["body", "query"], "msg": "field required"}],
        )
        assert err.request_id == "req-123"
        assert isinstance(err.detail, list)
