"""
Sources routes — document listing, detail retrieval, and deletion.

Endpoints
---------
GET    /sources                 — Paginated list of all ingested documents.
GET    /sources/{document_id}   — Full document record with all its chunks.
DELETE /sources/{document_id}   — Remove a document and all its chunks.

All database access goes through SQLAlchemy async sessions so results are
consistent with the ORM layer used during ingestion.
"""

from __future__ import annotations

import uuid
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Query, Request, status
from sqlalchemy import delete, func, select

from kb_rag.api.schemas import (
    ChunkOut,
    DeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentOut,
)
from kb_rag.storage.models import Chunk, Document
from kb_rag.storage.vector_store import _session

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/sources", tags=["sources"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _doc_to_out(doc: Document, chunk_count: int = 0) -> DocumentOut:
    """Convert a Document ORM row to a ``DocumentOut`` schema.

    Args:
        doc: SQLAlchemy Document instance.
        chunk_count: Pre-computed chunk count for this document.

    Returns:
        DocumentOut: Serialisable document summary.
    """
    meta: dict[str, Any] = doc.metadata_ or {}
    return DocumentOut(
        document_id=str(doc.id),
        title=meta.get("title"),
        source_type=meta.get("source_type"),
        source_path=meta.get("source_path"),
        source_url=meta.get("source_url"),
        content_hash=doc.content_hash,
        created_at=doc.created_at,
        chunk_count=chunk_count,
    )


def _chunk_to_out(chunk: Chunk) -> ChunkOut:
    """Convert a Chunk ORM row to a ``ChunkOut`` schema.

    Args:
        chunk: SQLAlchemy Chunk instance.

    Returns:
        ChunkOut: Serialisable chunk summary.
    """
    meta: dict[str, Any] = chunk.metadata_ or {}
    return ChunkOut(
        chunk_id=str(chunk.id),
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        token_count=meta.get("token_count"),
        metadata=meta,
    )


def _parse_uuid(value: str, label: str) -> uuid.UUID:
    """Parse a UUID string, raising 422 on invalid format.

    Args:
        value: Raw string to parse.
        label: Human-readable field name for error messages.

    Returns:
        uuid.UUID: Parsed UUID.

    Raises:
        HTTPException 422: If the value is not a valid UUID.
    """
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"'{label}' must be a valid UUID; got '{value}'.",
        ) from exc


# ---------------------------------------------------------------------------
# GET /sources
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List ingested documents",
    description=(
        "Returns a paginated list of all documents currently stored in the "
        "knowledge base, ordered by ingestion time (newest first)."
    ),
)
async def list_sources(
    request: Request,
    offset: int = Query(default=0, ge=0, description="Number of documents to skip"),
    limit: int = Query(default=20, ge=1, le=200, description="Maximum documents to return"),
    source_type: str | None = Query(
        default=None,
        description="Filter by source type (pdf, markdown, web, notion)",
    ),
) -> DocumentListResponse:
    """List all ingested documents with optional source_type filter.

    Args:
        request: Starlette request.
        offset: Pagination offset.
        limit: Pagination limit.
        source_type: Optional source-type filter.

    Returns:
        DocumentListResponse: Paginated document list with total count.
    """
    async with _session() as session:
        # Count query
        count_q = select(func.count()).select_from(Document)
        if source_type:
            count_q = count_q.where(
                Document.metadata_["source_type"].astext == source_type
            )
        total: int = (await session.execute(count_q)).scalar_one()

        # Fetch query
        data_q = (
            select(Document)
            .order_by(Document.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        if source_type:
            data_q = data_q.where(
                Document.metadata_["source_type"].astext == source_type
            )
        docs = (await session.execute(data_q)).scalars().all()

        # Chunk counts per document
        if docs:
            doc_ids = [d.id for d in docs]
            counts_q = (
                select(Chunk.document_id, func.count().label("cnt"))
                .where(Chunk.document_id.in_(doc_ids))
                .group_by(Chunk.document_id)
            )
            counts_rows = (await session.execute(counts_q)).all()
            counts: dict[uuid.UUID, int] = {row.document_id: row.cnt for row in counts_rows}
        else:
            counts = {}

    documents = [_doc_to_out(d, counts.get(d.id, 0)) for d in docs]

    logger.info(
        "sources_listed",
        total=total,
        returned=len(documents),
        offset=offset,
        limit=limit,
        request_id=getattr(request.state, "request_id", None),
    )

    return DocumentListResponse(
        documents=documents,
        total=total,
        offset=offset,
        limit=limit,
    )


# ---------------------------------------------------------------------------
# GET /sources/{document_id}
# ---------------------------------------------------------------------------


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document detail",
    description="Return a single document record with all its stored chunks.",
)
async def get_source(document_id: str, request: Request) -> DocumentDetailResponse:
    """Fetch a document and its chunks by UUID.

    Args:
        document_id: UUID string of the document.
        request: Starlette request.

    Returns:
        DocumentDetailResponse: Document summary plus all chunks.

    Raises:
        HTTPException 404: If no document with the given ID exists.
    """
    doc_uuid = _parse_uuid(document_id, "document_id")

    async with _session() as session:
        doc = await session.get(Document, doc_uuid)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )

        chunks_q = (
            select(Chunk)
            .where(Chunk.document_id == doc_uuid)
            .order_by(Chunk.chunk_index)
        )
        chunks = (await session.execute(chunks_q)).scalars().all()

    doc_out = _doc_to_out(doc, chunk_count=len(chunks))
    chunks_out = [_chunk_to_out(c) for c in chunks]

    logger.info(
        "source_fetched",
        document_id=document_id,
        chunk_count=len(chunks_out),
        request_id=getattr(request.state, "request_id", None),
    )

    return DocumentDetailResponse(document=doc_out, chunks=chunks_out)


# ---------------------------------------------------------------------------
# DELETE /sources/{document_id}
# ---------------------------------------------------------------------------


@router.delete(
    "/{document_id}",
    response_model=DeleteResponse,
    summary="Delete a document",
    description=(
        "Permanently remove a document and all its associated chunks from "
        "the knowledge base.  This action cannot be undone."
    ),
)
async def delete_source(document_id: str, request: Request) -> DeleteResponse:
    """Delete a document and all its chunks by UUID.

    Chunks are deleted first (FK cascade would handle it, but we record the
    count here for the response before deletion).

    Args:
        document_id: UUID string of the document to remove.
        request: Starlette request.

    Returns:
        DeleteResponse: Confirmation with count of chunks removed.

    Raises:
        HTTPException 404: If no document with the given ID exists.
    """
    doc_uuid = _parse_uuid(document_id, "document_id")

    async with _session() as session:
        doc = await session.get(Document, doc_uuid)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )

        # Count chunks before deletion
        count_q = (
            select(func.count())
            .select_from(Chunk)
            .where(Chunk.document_id == doc_uuid)
        )
        chunk_count: int = (await session.execute(count_q)).scalar_one()

        # Delete chunks explicitly for the count log (FK cascade covers it too)
        await session.execute(
            delete(Chunk).where(Chunk.document_id == doc_uuid)
        )
        await session.delete(doc)
        # Session commits via the _session context manager

    logger.info(
        "source_deleted",
        document_id=document_id,
        chunks_deleted=chunk_count,
        request_id=getattr(request.state, "request_id", None),
    )

    return DeleteResponse(
        document_id=document_id,
        chunks_deleted=chunk_count,
        message=f"Document '{document_id}' and {chunk_count} chunks have been deleted.",
    )
