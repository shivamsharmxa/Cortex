"""
Pydantic request / response schemas for the kb-rag API.

All public API shapes are defined here so they can be imported by both
the route modules and the OpenAPI documentation generator.

Schema groups
-------------
Ingest   — document submission and job-status polling
Query    — RAG query (non-streaming and streaming)
Sources  — document listing, detail, and deletion
Health   — liveness / readiness probes
Error    — structured error envelope
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared enumerations
# ---------------------------------------------------------------------------


class SourceType(str, Enum):
    """Supported ingest source types."""

    PDF = "pdf"
    MARKDOWN = "markdown"
    WEB = "web"
    NOTION = "notion"


class JobStatus(str, Enum):
    """Lifecycle states of an ingest job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Ingest schemas
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    """Request body for triggering a document ingestion job."""

    source_type: SourceType = Field(
        ...,
        description="Type of source document to ingest",
        examples=["pdf", "markdown", "web"],
    )
    source_path: str | None = Field(
        default=None,
        description="Absolute file-system path (for pdf / markdown sources)",
        examples=["/data/docs/report.pdf"],
    )
    source_url: str | None = Field(
        default=None,
        description="URL to fetch (for web / notion sources)",
        examples=["https://example.com/article"],
    )
    title: str | None = Field(
        default=None,
        description="Human-readable title override. Inferred from the document when absent.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary metadata key/value pairs attached to all generated chunks.",
    )


class IngestResponse(BaseModel):
    """Response returned immediately after an ingest job is enqueued."""

    job_id: str = Field(..., description="Unique identifier for the background ingest job")
    status: JobStatus = Field(..., description="Initial job status (always 'pending')")
    message: str = Field(..., description="Human-readable status message")


class JobStatusResponse(BaseModel):
    """Detailed status of an asynchronous ingest job."""

    job_id: str = Field(..., description="Job identifier")
    status: JobStatus = Field(..., description="Current job lifecycle state")
    created_at: datetime | None = Field(default=None, description="When the job was enqueued")
    started_at: datetime | None = Field(default=None, description="When the job began processing")
    completed_at: datetime | None = Field(default=None, description="When the job finished")
    document_id: str | None = Field(
        default=None,
        description="UUID of the ingested document (set on completion)",
    )
    chunk_count: int | None = Field(
        default=None,
        description="Number of chunks created (set on completion)",
    )
    error: str | None = Field(
        default=None,
        description="Error message if status is 'failed'",
    )


# ---------------------------------------------------------------------------
# Query schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    """Request body for a RAG query."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural language question to answer from the knowledge base",
        examples=["What are the key findings in the Q3 report?"],
    )
    filters: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Metadata pre-filter applied before vector search. "
            "Keys are metadata fields; values are exact-match strings. "
            "Example: {\"source_type\": \"pdf\"}"
        ),
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Override the configured rerank_top_n for this request",
    )
    run_guardrails: bool = Field(
        default=True,
        description="Whether to run the two-stage faithfulness guardrail",
    )


class CitationOut(BaseModel):
    """A single resolved citation in the query response."""

    ref_id: int = Field(..., description="Numeric index matching [SOURCE_N] in the answer")
    document_title: str | None = Field(default=None, description="Title of the source document")
    source_path: str | None = Field(default=None, description="Local file path of the source")
    source_url: str | None = Field(default=None, description="Remote URL of the source")
    page_number: int | None = Field(default=None, description="Page number within a PDF")
    heading_path: str | None = Field(
        default=None,
        description="Breadcrumb heading path (e.g. 'Introduction > Background')",
    )
    excerpt: str = Field(..., description="First 200 characters of the chunk content")
    relevance_score: float = Field(..., description="Retrieval / rerank score (0.0 – 1.0)")


class SourceNodeOut(BaseModel):
    """A retrieved context chunk included with the query response."""

    ref_id: int = Field(..., description="1-based index matching [SOURCE_N] in the answer")
    chunk_id: str = Field(..., description="UUID of the chunk")
    document_id: str = Field(..., description="UUID of the parent document")
    content: str = Field(..., description="Full chunk text (possibly context-expanded)")
    original_content: str = Field(..., description="Original indexed chunk text")
    score: float = Field(..., description="Final retrieval score")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")


class GuardrailResultOut(BaseModel):
    """Faithfulness guardrail outcome included with every query response."""

    passed: bool = Field(..., description="True if the answer meets the faithfulness threshold")
    faithfulness_score: float = Field(
        ...,
        description="Float in [0.0, 1.0]. Higher = more faithful to the retrieved context.",
    )
    triggered: bool = Field(
        ...,
        description="True if any guardrail stage flagged the answer",
    )
    fast_check_triggered: bool = Field(..., description="True if the NER/regex stage flagged")
    llm_check_triggered: bool = Field(..., description="True if the LLM self-check was run")
    disclaimer_prepended: bool = Field(
        ...,
        description="True if a faithfulness warning was prepended to the answer",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Specific claims identified as unsupported by the LLM self-check",
    )


class QueryResponse(BaseModel):
    """Complete response to a RAG query."""

    query_id: str = Field(..., description="Unique identifier for this query")
    answer: str = Field(
        ...,
        description="LLM-generated answer with inline [SOURCE_N] citation markers",
    )
    citations: list[CitationOut] = Field(
        default_factory=list,
        description="Resolved citations for every reference that appears in the answer",
    )
    source_nodes: list[SourceNodeOut] = Field(
        default_factory=list,
        description="All retrieved chunks (cited and uncited)",
    )
    uncited_source_ids: list[int] = Field(
        default_factory=list,
        description="ref_ids of sources retrieved but not cited in the answer",
    )
    guardrail: GuardrailResultOut | None = Field(
        default=None,
        description="Faithfulness guardrail result (None when run_guardrails=False)",
    )
    latency_ms: dict[str, float] = Field(
        default_factory=dict,
        description="Per-stage latency breakdown in milliseconds",
    )


# ---------------------------------------------------------------------------
# Sources schemas
# ---------------------------------------------------------------------------


class DocumentOut(BaseModel):
    """Summary representation of an ingested document."""

    document_id: str = Field(..., description="UUID of the document")
    title: str | None = Field(default=None, description="Document title")
    source_type: str | None = Field(default=None, description="Source type tag")
    source_path: str | None = Field(default=None, description="Local file path")
    source_url: str | None = Field(default=None, description="Remote URL")
    content_hash: str | None = Field(
        default=None,
        description="SHA-256 hash of the source content (deduplication key)",
    )
    created_at: datetime | None = Field(default=None, description="Ingest timestamp")
    chunk_count: int = Field(default=0, description="Number of chunks stored for this document")


class DocumentListResponse(BaseModel):
    """Paginated list of ingested documents."""

    documents: list[DocumentOut] = Field(..., description="Page of document summaries")
    total: int = Field(..., description="Total document count (before pagination)")
    offset: int = Field(..., description="Offset used for this page")
    limit: int = Field(..., description="Limit used for this page")


class ChunkOut(BaseModel):
    """A single chunk belonging to a document."""

    chunk_id: str = Field(..., description="UUID of the chunk")
    chunk_index: int = Field(..., description="Sequential position within the document")
    content: str = Field(..., description="Full chunk text")
    token_count: int | None = Field(default=None, description="Approximate token count")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentDetailResponse(BaseModel):
    """Full document record with its chunks."""

    document: DocumentOut = Field(..., description="Document summary")
    chunks: list[ChunkOut] = Field(..., description="All chunks belonging to the document")


class DeleteResponse(BaseModel):
    """Confirmation of a document deletion."""

    document_id: str = Field(..., description="UUID of the deleted document")
    chunks_deleted: int = Field(..., description="Number of chunks removed")
    message: str = Field(..., description="Human-readable confirmation")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class ComponentStatus(BaseModel):
    """Status of a single infrastructure component."""

    status: str = Field(..., description="'ok', 'degraded', or 'unavailable'")
    latency_ms: float | None = Field(default=None, description="Ping latency")
    detail: str | None = Field(default=None, description="Additional diagnostic info")


class HealthResponse(BaseModel):
    """API health / readiness probe response."""

    status: str = Field(..., description="'ok' when all components are reachable")
    version: str = Field(..., description="Application version string")
    environment: str = Field(..., description="Runtime environment tag")
    uptime_seconds: float = Field(..., description="Seconds since the API process started")
    components: dict[str, ComponentStatus] = Field(
        default_factory=dict,
        description="Per-component health details (postgres, redis, chroma)",
    )


# ---------------------------------------------------------------------------
# Error envelope
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    """Structured error response envelope returned on 4xx / 5xx."""

    error: str = Field(..., description="Short error code (snake_case)")
    message: str = Field(..., description="Human-readable error description")
    request_id: str | None = Field(
        default=None, description="Request ID for log correlation"
    )
    detail: Any | None = Field(
        default=None,
        description="Additional structured detail (validation errors, etc.)",
    )
