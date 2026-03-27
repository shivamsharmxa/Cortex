"""
SQLAlchemy ORM models for kb-rag.

These models serve two purposes:
1. They provide the ``Base.metadata`` object that Alembic reads to auto-generate
   schema migrations.
2. They are used by the async storage layer (Phase 3) for typed DB operations.

Design choices
--------------
- UUID primary keys: avoids monotonic-ID enumeration attacks and allows
  client-side ID generation without a DB round-trip.
- JSONB metadata: a typed escape hatch that avoids schema churn for
  source-specific fields while still supporting GIN-indexed containment queries.
- ``updated_at`` uses a server-side ``onupdate`` so it is always accurate
  regardless of whether the update comes from the ORM or raw SQL.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models.

    Alembic's env.py imports ``Base.metadata`` to discover tables
    for auto-generated migrations.
    """


# Must match EMBEDDING_DIMS in the Alembic migration and EMBEDDING_DIMENSIONS in .env.
EMBEDDING_DIMS: int = 1536


class Document(Base):
    """Represents a single ingested source document."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        comment="Stable document identifier (UUID v4)",
    )
    source_type: Mapped[str] = mapped_column(
        String(32), nullable=False,
        comment="Loader type: 'pdf', 'markdown', 'web', 'notion'",
    )
    source_path: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="Local filesystem path (file-based sources only)"
    )
    source_url: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="Remote URL (web/Notion sources only)"
    )
    title: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="Extracted or inferred document title"
    )
    content_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True,
        comment="SHA-256 hex digest of raw content — used for change detection",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(),
        comment="Timestamp of first ingestion",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        server_default=func.now(), onupdate=func.now(),
        comment="Timestamp of most recent re-ingestion",
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False,
        default=dict, server_default="'{}'::jsonb",
        comment="Source-specific metadata (author, tags, notion_page_id, etc.)",
    )

    chunks: Mapped[list[Chunk]] = relationship(
        "Chunk", back_populates="document",
        cascade="all, delete-orphan", lazy="select",
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id!s} title={self.title!r} source_type={self.source_type!r}>"


class Chunk(Base):
    """Represents a single text chunk derived from a Document."""

    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
        comment="Stable chunk identifier (UUID v4)",
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False, comment="Parent document FK",
    )
    chunk_index: Mapped[int] = mapped_column(
        Integer, nullable=False,
        comment="Zero-based position of this chunk within the parent document",
    )
    content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="Raw text content of the chunk"
    )
    token_count: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="Approximate token count (tiktoken cl100k_base)"
    )
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMS), nullable=True,
        comment=f"Dense embedding vector ({EMBEDDING_DIMS} dimensions)",
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False,
        default=dict, server_default="'{}'::jsonb",
        comment=(
            "Chunk metadata: source_type, heading_path, page_number, "
            "keywords, generated_questions, sentence_window, etc."
        ),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(),
        comment="Timestamp when this chunk was inserted",
    )

    document: Mapped[Document] = relationship(
        "Document", back_populates="chunks", lazy="select"
    )

    def __repr__(self) -> str:
        return (
            f"<Chunk id={self.id!s} document_id={self.document_id!s} "
            f"index={self.chunk_index} tokens={self.token_count}>"
        )
