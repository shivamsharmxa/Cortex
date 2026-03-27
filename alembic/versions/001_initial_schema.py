"""Initial schema: documents + chunks tables with HNSW vector index.

Revision ID: 001
Revises:
Create Date: 2026-03-25 00:00:00.000000

Schema design notes
-------------------
documents
    One row per ingested source. content_hash (SHA-256) enables idempotent
    re-ingestion — unchanged files are skipped without touching this row.

chunks
    One row per text chunk. embedding uses pgvector's vector(N) type.
    metadata JSONB stores keywords, generated questions, heading paths,
    sentence window context.

HNSW index
    Chosen over IVFFlat: no training step needed, O(log N) insert, higher
    recall at top-10. m=16 / ef_construction=64 are pgvector's recommended
    defaults for a good recall / build-time trade-off.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID

EMBEDDING_DIMS = 1536

revision: str = "001"
down_revision: str | None = None
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Create documents and chunks tables with all required indexes."""

    # Extensions — idempotent; also run in the docker init script
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')

    # ------------------------------------------------------------------
    # documents
    # ------------------------------------------------------------------
    op.create_table(
        "documents",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True,
            server_default=sa.text("uuid_generate_v4()"), nullable=False,
        ),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False,
            server_default=sa.text("NOW()"),
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False,
            server_default=sa.text("NOW()"),
        ),
        sa.Column(
            "metadata", JSONB, nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    op.create_index("ix_documents_content_hash", "documents", ["content_hash"], unique=True)
    op.create_index(
        "ix_documents_source_path", "documents", ["source_path"],
        unique=False,
        postgresql_where=sa.text("source_path IS NOT NULL"),
    )
    op.create_index(
        "ix_documents_metadata_gin", "documents", ["metadata"], postgresql_using="gin"
    )

    # ------------------------------------------------------------------
    # chunks
    # ------------------------------------------------------------------
    op.create_table(
        "chunks",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True,
            server_default=sa.text("uuid_generate_v4()"), nullable=False,
        ),
        sa.Column(
            "document_id", UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMS), nullable=True),
        sa.Column(
            "metadata", JSONB, nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )

    # Covering index: ordered chunk retrieval per document
    op.create_index(
        "ix_chunks_document_id_chunk_index",
        "chunks", ["document_id", "chunk_index"], unique=True,
    )

    # HNSW approximate nearest-neighbour index
    # m=16: max edges per layer   ef_construction=64: search width during build
    op.execute(
        """
        CREATE INDEX ix_chunks_embedding_hnsw
        ON chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """
    )

    # GIN index for JSONB metadata containment queries
    op.create_index(
        "ix_chunks_metadata_gin", "chunks", ["metadata"], postgresql_using="gin"
    )


def downgrade() -> None:
    """Drop chunks then documents (FK order)."""
    op.drop_table("chunks")
    op.drop_table("documents")
