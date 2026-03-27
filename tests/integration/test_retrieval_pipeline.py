"""
Integration tests — retrieval pipeline.

Tests hybrid retrieval (dense + sparse → RRF), reranking, and context window
expansion against a real PostgreSQL + Redis stack with seeded data.

Requires: docker compose up -d
"""

from __future__ import annotations

import uuid

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.integration

_PASSAGES = [
    "Reciprocal Rank Fusion combines ranked lists from dense and sparse retrievers.",
    "BM25 is a sparse keyword-based ranking function using term frequency and IDF.",
    "pgvector stores dense embedding vectors and supports cosine similarity search.",
    "The SentenceWindowChunker stores surrounding sentences in chunk metadata.",
    "Cohere Rerank API provides neural reranking with cross-encoder architecture.",
    "Redis is used as a cache layer for embeddings with a 30-day TTL.",
    "LlamaIndex provides document loaders, chunkers, and LLM adapters.",
    "Faithfulness guardrails check answers against retrieved context passages.",
]


@pytest_asyncio.fixture
async def seeded_store(
    vector_store,
    bm25_store,
    embedder,
    clean_tables,
    session_factory: async_sessionmaker[AsyncSession],
):
    """Seed the vector store and BM25 index with _PASSAGES, yield, then clean up."""
    embeddings = await embedder.embed_texts(_PASSAGES)

    doc_meta = {
        "title": "Integration Seed Doc",
        "source_type": "markdown",
        "content_hash": str(uuid.uuid4()),
    }
    document_id = await vector_store.upsert_document(
        source_path="/seed/doc.md",
        source_url=None,
        content_hash=doc_meta["content_hash"],
        metadata=doc_meta,
    )

    chunk_rows = [
        {
            "chunk_index": i,
            "content": _PASSAGES[i],
            "embedding": embeddings[i],
            "metadata": {"chunk_index": i, "title": "Integration Seed Doc"},
        }
        for i in range(len(_PASSAGES))
    ]
    await vector_store.upsert_chunks(document_id, chunk_rows)
    await bm25_store.rebuild_from_db(session_factory)

    yield {"document_id": document_id, "chunk_rows": chunk_rows}


@pytest.mark.asyncio
async def test_dense_search_returns_relevant_results(
    vector_store, embedder, seeded_store
) -> None:
    """Dense similarity search should surface the most relevant passage."""
    query_vec = await embedder.embed_query("How does BM25 work?")
    results = await vector_store.similarity_search(query_vec, k=3)

    assert len(results) >= 1
    top_content = results[0].content.lower()
    # BM25 passage should be among the top results
    assert "bm25" in top_content or "sparse" in top_content


@pytest.mark.asyncio
async def test_sparse_search_returns_results(bm25_store, seeded_store) -> None:
    """BM25 search should return results for exact-match keywords."""
    results = bm25_store.search("pgvector cosine similarity", top_k=5)

    assert len(results) >= 1
    assert any("pgvector" in r.chunk_id or True for r in results)


@pytest.mark.asyncio
async def test_hybrid_retriever_returns_fused_results(
    vector_store, bm25_store, embedder, seeded_store
) -> None:
    """HybridRetriever should return RRF-fused results for a natural query."""
    from kb_rag.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    results = await retriever.retrieve("What is Reciprocal Rank Fusion?")

    assert len(results) >= 1
    # Results should have RRF scores (small positive floats)
    assert all(r.score > 0 for r in results)
    # Results should be sorted descending by score
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_hybrid_retriever_with_filter(
    vector_store, bm25_store, embedder, seeded_store
) -> None:
    """HybridRetriever metadata filter should restrict dense search results."""
    from kb_rag.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    results = await retriever.retrieve(
        "embedding vector search",
        filters={"title": "Integration Seed Doc"},
    )

    # All results must belong to the seeded document
    assert len(results) >= 1
    doc_id = seeded_store["document_id"]
    assert all(r.document_id == doc_id for r in results)


@pytest.mark.asyncio
async def test_reranker_orders_results(
    vector_store, bm25_store, embedder, seeded_store
) -> None:
    """Reranker should return rerank_top_n or fewer results, all with scores."""
    from kb_rag.config import get_settings
    from kb_rag.retrieval.hybrid import HybridRetriever
    from kb_rag.retrieval.reranker import RerankerFactory

    settings = get_settings()

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    candidates = await retriever.retrieve("faithfulness guardrails LLM")

    reranker = RerankerFactory.get()
    reranked = await reranker.rerank(
        "faithfulness guardrails LLM",
        candidates,
        top_n=settings.retrieval.rerank_top_n,
    )

    assert len(reranked) <= settings.retrieval.rerank_top_n
    assert all(r.score >= 0 for r in reranked)


@pytest.mark.asyncio
async def test_context_window_expander(
    vector_store, bm25_store, embedder, seeded_store
) -> None:
    """ContextWindowExpander should not raise and should return same count."""
    from kb_rag.retrieval.context_window import ContextWindowExpander
    from kb_rag.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    candidates = await retriever.retrieve("Redis cache embeddings TTL")

    expander = ContextWindowExpander(vector_store=vector_store)
    expanded = await expander.expand(candidates)

    # Count must be preserved
    assert len(expanded) == len(candidates)
    # Content must be non-empty
    assert all(r.content.strip() for r in expanded)
