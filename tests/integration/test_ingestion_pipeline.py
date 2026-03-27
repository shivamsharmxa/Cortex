"""
Integration tests — full ingestion pipeline.

Tests the path: Markdown text → chunk → embed → upsert (pgvector) → BM25 rebuild.
Requires: docker compose up -d (postgres + redis)
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb_rag.storage.models import Chunk, Document

pytestmark = pytest.mark.integration

_SAMPLE_MD = """\
---
title: "Integration Test Doc"
---

# Introduction

This is a sample document used for integration testing.
It contains several sentences so the chunker has material to work with.

## Details

The kb-rag system uses hybrid retrieval combining dense vector search with
BM25 keyword search. Results are fused using Reciprocal Rank Fusion (RRF).

## Conclusion

Integration tests verify the full pipeline end-to-end against real services.
"""


@pytest.fixture
def sample_md_file() -> Path:
    """Write the sample Markdown to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(_SAMPLE_MD)
        path = Path(fh.name)
    yield path
    path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_markdown_loader_returns_documents(sample_md_file: Path) -> None:
    """MarkdownLoader should return at least one document with metadata."""
    from kb_rag.ingestion.loaders import MarkdownLoader

    loader = MarkdownLoader()
    docs = await loader.load(str(sample_md_file))

    assert len(docs) >= 1
    assert docs[0].metadata.get("source_type") == "markdown"
    assert docs[0].metadata.get("title") == "Integration Test Doc"


@pytest.mark.asyncio
async def test_chunker_produces_nodes(sample_md_file: Path) -> None:
    """ChunkerFactory should chunk a loaded document into ≥ 1 nodes."""
    from kb_rag.config import get_settings
    from kb_rag.ingestion.chunker import ChunkerFactory
    from kb_rag.ingestion.loaders import MarkdownLoader

    loader = MarkdownLoader()
    docs = await loader.load(str(sample_md_file))

    settings = get_settings()
    chunker = ChunkerFactory.get(settings.embedding.model_name)
    nodes = chunker.chunk(docs[0])

    assert len(nodes) >= 1
    for node in nodes:
        assert node.get_content().strip()


@pytest.mark.asyncio
async def test_embedder_produces_correct_dimensions(embedder) -> None:
    """Embedder should return vectors of the configured dimensionality."""
    from kb_rag.config import get_settings

    settings = get_settings()
    texts = ["Hello world", "This is a test sentence."]
    vectors = await embedder.embed_texts(texts)

    assert len(vectors) == 2
    assert len(vectors[0]) == settings.embedding.dimensions
    assert len(vectors[1]) == settings.embedding.dimensions


@pytest.mark.asyncio
async def test_vector_store_upsert_and_retrieve(
    vector_store,
    embedder,
    clean_tables,
    sample_md_file: Path,
) -> None:
    """Documents and chunks upserted to pgvector should be retrievable."""
    from kb_rag.config import get_settings
    from kb_rag.ingestion.chunker import ChunkerFactory
    from kb_rag.ingestion.loaders import MarkdownLoader

    settings = get_settings()

    loader = MarkdownLoader()
    docs = await loader.load(str(sample_md_file))
    chunker = ChunkerFactory.get(settings.embedding.model_name)
    nodes = chunker.chunk(docs[0])
    texts = [n.get_content() for n in nodes]
    embeddings = await embedder.embed_texts(texts)

    doc_meta = docs[0].metadata or {}
    doc_meta.setdefault("content_hash", str(uuid.uuid4()))

    document_id = await vector_store.upsert_document(
        source_path=str(sample_md_file),
        source_url=None,
        content_hash=doc_meta["content_hash"],
        metadata=doc_meta,
    )
    assert document_id is not None

    chunk_rows = [
        {
            "chunk_index": i,
            "content": nodes[i].get_content(),
            "embedding": embeddings[i],
            "metadata": {"chunk_index": i},
        }
        for i in range(len(nodes))
    ]
    await vector_store.upsert_chunks(document_id, chunk_rows)

    # Similarity search should return the document's chunks
    query_vec = await embedder.embed_query("What is hybrid retrieval?")
    results = await vector_store.similarity_search(query_vec, k=5)

    assert len(results) >= 1
    assert all(r.document_id == document_id for r in results)


@pytest.mark.asyncio
async def test_upsert_is_idempotent(
    vector_store,
    embedder,
    clean_tables,
    sample_md_file: Path,
) -> None:
    """Upserting the same content_hash twice should not duplicate the document."""
    from kb_rag.ingestion.loaders import MarkdownLoader

    loader = MarkdownLoader()
    docs = await loader.load(str(sample_md_file))
    meta = docs[0].metadata or {}
    content_hash = "fixed-hash-for-idempotency-test"
    meta["content_hash"] = content_hash

    id1 = await vector_store.upsert_document(
        source_path=str(sample_md_file),
        source_url=None,
        content_hash=content_hash,
        metadata=meta,
    )
    id2 = await vector_store.upsert_document(
        source_path=str(sample_md_file),
        source_url=None,
        content_hash=content_hash,
        metadata=meta,
    )

    assert id1 == id2


@pytest.mark.asyncio
async def test_bm25_rebuild_and_search(
    bm25_store,
    vector_store,
    embedder,
    clean_tables,
    session_factory: async_sessionmaker[AsyncSession],
    sample_md_file: Path,
) -> None:
    """BM25 search should return results after rebuild from DB."""
    from kb_rag.config import get_settings
    from kb_rag.ingestion.chunker import ChunkerFactory
    from kb_rag.ingestion.loaders import MarkdownLoader

    settings = get_settings()

    loader = MarkdownLoader()
    docs = await loader.load(str(sample_md_file))
    chunker = ChunkerFactory.get(settings.embedding.model_name)
    nodes = chunker.chunk(docs[0])
    texts = [n.get_content() for n in nodes]
    embeddings = await embedder.embed_texts(texts)

    doc_meta = docs[0].metadata or {}
    doc_meta["content_hash"] = str(uuid.uuid4())

    document_id = await vector_store.upsert_document(
        source_path=str(sample_md_file),
        source_url=None,
        content_hash=doc_meta["content_hash"],
        metadata=doc_meta,
    )
    await vector_store.upsert_chunks(document_id, [
        {
            "chunk_index": i,
            "content": nodes[i].get_content(),
            "embedding": embeddings[i],
            "metadata": {"chunk_index": i},
        }
        for i in range(len(nodes))
    ])

    await bm25_store.rebuild_from_db(session_factory)

    results = bm25_store.search("hybrid retrieval BM25", top_k=5)
    assert len(results) >= 1
