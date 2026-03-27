"""
pgvector-backed vector store for kb-rag.

Responsibilities
----------------
- Async session management (asyncpg + SQLAlchemy 2.0 async API)
- Batch upsert of chunk embeddings (ON CONFLICT DO UPDATE)
- Approximate nearest-neighbour search via HNSW + cosine distance (<=>)
- Metadata pre-filtering via JSONB containment (@>)
- Document deletion with cascade to all child chunks

Why asyncpg?
    asyncpg is 3–5× faster than psycopg2 under concurrent async load and
    has first-class support for PostgreSQL binary protocol, which pgvector
    uses to transfer vector data efficiently.

Session lifecycle
    A single AsyncEngine is created once per process (singleton via
    ``get_vector_store()``). Each public method opens a short-lived session,
    commits, and closes — no session is held across requests.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import structlog
from sqlalchemy import cast, select, text
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from kb_rag.config import get_settings
from kb_rag.storage.models import Chunk, Document

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class VectorStoreError(Exception):
    """Raised when a vector store operation fails."""


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """A single result from a vector similarity search.

    Attributes:
        chunk_id: UUID of the matching chunk.
        document_id: UUID of the parent document.
        content: Raw text content of the chunk.
        metadata: Full chunk metadata dict.
        score: Similarity score (1 - cosine_distance, higher = more similar).
        rank: 1-based rank in the result list (set by the retriever).
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    metadata: dict[str, Any]
    score: float
    rank: int = 0


# ---------------------------------------------------------------------------
# Engine factory (module-level singleton)
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _get_engine() -> AsyncEngine:
    """Return (or create) the module-level async engine singleton.

    Returns:
        AsyncEngine: Configured async SQLAlchemy engine.
    """
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        db = settings.database
        _engine = create_async_engine(
            db.async_url,
            pool_size=db.pool_size,
            max_overflow=db.max_overflow,
            echo=db.echo_sql,
            pool_pre_ping=True,   # validate connections before use
        )
        _session_factory = async_sessionmaker(
            _engine, expire_on_commit=False, class_=AsyncSession
        )
        logger.info("async_engine_created", host=db.host, db=db.db)
    return _engine


@asynccontextmanager
async def _session() -> AsyncIterator[AsyncSession]:
    """Context manager that yields a short-lived async database session.

    Commits on success, rolls back on exception, always closes.

    Yields:
        AsyncSession: Active database session.

    Raises:
        VectorStoreError: Wraps any SQLAlchemy exceptions.
    """
    _get_engine()  # ensure engine and factory are initialised
    assert _session_factory is not None
    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception as exc:
            await session.rollback()
            raise VectorStoreError(f"Database operation failed: {exc}") from exc


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------


class VectorStore:
    """Async pgvector adapter for chunk storage and similarity search.

    Usage
    -----
        store = VectorStore()
        await store.upsert_chunks(chunk_nodes)
        results = await store.similarity_search(query_vector, top_k=20)
    """

    async def upsert_document(
        self,
        document_id: uuid.UUID,
        source_type: str,
        content_hash: str,
        metadata: dict[str, Any],
        source_path: str | None = None,
        source_url: str | None = None,
        title: str | None = None,
    ) -> None:
        """Upsert a document row (insert or update on content_hash conflict).

        Args:
            document_id: Client-generated UUID for the document.
            source_type: Loader type ('pdf', 'markdown', 'web', 'notion').
            content_hash: SHA-256 of the raw source content.
            metadata: Source-specific metadata dict.
            source_path: Local file path (optional).
            source_url: Remote URL (optional).
            title: Document title (optional).
        """
        stmt = insert(Document).values(
            id=document_id,
            source_type=source_type,
            source_path=source_path,
            source_url=source_url,
            title=title,
            content_hash=content_hash,
            metadata_=metadata,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["content_hash"],
            set_={
                "source_path": stmt.excluded.source_path,
                "source_url": stmt.excluded.source_url,
                "title": stmt.excluded.title,
                "metadata_": stmt.excluded.metadata_,
                "updated_at": text("NOW()"),
            },
        )
        async with _session() as session:
            await session.execute(stmt)

        logger.info(
            "document_upserted",
            document_id=str(document_id),
            source_type=source_type,
            content_hash=content_hash[:12] + "...",
        )

    async def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> int:
        """Batch upsert chunk rows with their embeddings.

        Uses PostgreSQL ``ON CONFLICT DO UPDATE`` keyed on
        ``(document_id, chunk_index)`` so re-ingestion is idempotent.

        Args:
            chunks: List of chunk dicts with keys:
                    id, document_id, chunk_index, content, token_count,
                    embedding (list[float] | None), metadata.

        Returns:
            int: Number of rows inserted or updated.

        Raises:
            VectorStoreError: On database error.
        """
        if not chunks:
            return 0

        rows = [
            {
                "id": c["id"],
                "document_id": c["document_id"],
                "chunk_index": c["chunk_index"],
                "content": c["content"],
                "token_count": c["token_count"],
                "embedding": c.get("embedding"),
                "metadata_": c.get("metadata", {}),
            }
            for c in chunks
        ]

        stmt = insert(Chunk).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["document_id", "chunk_index"],
            set_={
                "content": stmt.excluded.content,
                "token_count": stmt.excluded.token_count,
                "embedding": stmt.excluded.embedding,
                "metadata_": stmt.excluded.metadata_,
            },
        )

        async with _session() as session:
            result = await session.execute(stmt)

        n = len(chunks)
        logger.info(
            "chunks_upserted",
            count=n,
            document_id=str(chunks[0]["document_id"]) if chunks else None,
        )
        return n

    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Find the top-k most similar chunks by cosine distance.

        Uses the HNSW index created in the initial migration for
        sub-millisecond approximate nearest-neighbour lookup.

        Args:
            query_embedding: Query vector (must match stored dimensions).
            top_k: Maximum number of results to return.
            filters: Optional JSONB containment filter, e.g.
                     ``{"source_type": "pdf"}`` or ``{"document_id": "..."}``.

        Returns:
            list[SearchResult]: Top-k results ordered by similarity (desc).

        Raises:
            VectorStoreError: On database error.
        """
        from pgvector.sqlalchemy import Vector  # type: ignore[import]

        query_vec = cast(query_embedding, Vector)
        distance_col = Chunk.embedding.cosine_distance(query_vec).label("distance")

        stmt = (
            select(Chunk, distance_col)
            .filter(Chunk.embedding.isnot(None))
            .order_by(distance_col)
            .limit(top_k)
        )

        if filters:
            stmt = stmt.filter(
                Chunk.metadata_.op("@>")(cast(filters, JSONB))
            )

        async with _session() as session:
            rows = (await session.execute(stmt)).all()

        results: list[SearchResult] = []
        for rank, (chunk, distance) in enumerate(rows, start=1):
            score = 1.0 - float(distance)   # convert distance → similarity
            results.append(
                SearchResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    metadata=chunk.metadata_,
                    score=score,
                    rank=rank,
                )
            )

        logger.info(
            "similarity_search_complete",
            top_k=top_k,
            returned=len(results),
            filters=filters,
        )
        return results

    async def get_chunks_by_document(
        self, document_id: uuid.UUID, order_by_index: bool = True
    ) -> list[Chunk]:
        """Retrieve all chunks belonging to a document.

        Args:
            document_id: The document's UUID.
            order_by_index: If True, results are ordered by chunk_index.

        Returns:
            list[Chunk]: ORM Chunk instances.
        """
        stmt = select(Chunk).filter(Chunk.document_id == document_id)
        if order_by_index:
            stmt = stmt.order_by(Chunk.chunk_index)

        async with _session() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return list(rows)

    async def get_adjacent_chunks(
        self,
        document_id: uuid.UUID,
        chunk_index: int,
        n: int = 1,
    ) -> list[Chunk]:
        """Retrieve the n chunks immediately before and after a given chunk.

        Used by context_window.py for SemanticChunker context expansion.

        Args:
            document_id: Parent document UUID.
            chunk_index: Zero-based index of the reference chunk.
            n: Number of adjacent chunks on each side.

        Returns:
            list[Chunk]: Adjacent chunks ordered by chunk_index.
        """
        lo = max(0, chunk_index - n)
        hi = chunk_index + n

        stmt = (
            select(Chunk)
            .filter(
                Chunk.document_id == document_id,
                Chunk.chunk_index >= lo,
                Chunk.chunk_index <= hi,
                Chunk.chunk_index != chunk_index,
            )
            .order_by(Chunk.chunk_index)
        )

        async with _session() as session:
            rows = (await session.execute(stmt)).scalars().all()
        return list(rows)

    async def delete_document(self, document_id: uuid.UUID) -> None:
        """Delete a document and all its chunks.

        The FK constraint has ``ON DELETE CASCADE`` so deleting the Document
        row automatically removes all child Chunk rows.

        Args:
            document_id: UUID of the document to delete.
        """
        from sqlalchemy import delete as sql_delete

        async with _session() as session:
            await session.execute(
                sql_delete(Document).where(Document.id == document_id)
            )

        logger.info("document_deleted", document_id=str(document_id))

    async def document_exists(self, content_hash: str) -> bool:
        """Check whether a document with the given content hash already exists.

        Used by the ingest worker to skip unchanged files.

        Args:
            content_hash: SHA-256 hex digest of the source content.

        Returns:
            bool: True if a document with this hash exists.
        """
        stmt = select(Document.id).filter(Document.content_hash == content_hash).limit(1)
        async with _session() as session:
            result = (await session.execute(stmt)).first()
        return result is not None
