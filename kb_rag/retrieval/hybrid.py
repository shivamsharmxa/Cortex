"""
Hybrid retriever using Reciprocal Rank Fusion (RRF).

Pipeline
--------
1. Embed the query (async, cached).
2. Dense search  → top_k × 2 candidates from pgvector / Chroma.
3. Sparse search → top_k × 2 candidates from BM25.
4. RRF fusion    → score(d) = Σ 1 / (k + rank_i) for each list.
5. Fetch content for BM25-only candidates (not returned by dense search).
6. Return top_k fused results ordered by RRF score.

Why RRF?
    RRF is parameter-free (k=60 empirically validated), handles different
    score scales between dense and sparse, and consistently outperforms
    simple score interpolation on BEIR benchmarks.

Latency
    Every stage is individually timed and logged so slow stages are easy
    to identify in production dashboards.
"""

from __future__ import annotations

import dataclasses
import time
import uuid
from typing import Any

import structlog
from sqlalchemy import select

from kb_rag.config import get_settings
from kb_rag.embeddings.embedder import BaseEmbedder
from kb_rag.storage.bm25_store import BM25Result, BM25Store, BM25StoreError
from kb_rag.storage.models import Chunk
from kb_rag.storage.vector_store import SearchResult, VectorStore, VectorStoreError, _session

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class RetrievalError(Exception):
    """Raised when the retrieval pipeline fails.

    Carries the failed stage name so callers can surface meaningful errors.
    """

    def __init__(self, message: str, stage: str = "unknown") -> None:
        super().__init__(message)
        self.stage = stage

    @classmethod
    def embedding_failed(cls, cause: BaseException) -> "RetrievalError":
        """Factory for embedding-stage failures."""
        return cls(f"Query embedding failed: {cause}", stage="embed")

    @classmethod
    def both_searches_empty(cls) -> "RetrievalError":
        """Factory for the case where both dense and sparse return nothing."""
        return cls("Both dense and sparse search returned no results.", stage="search")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _elapsed_ms(start: float) -> float:
    """Return milliseconds elapsed since ``start`` (perf_counter value).

    Args:
        start: Value from ``time.perf_counter()`` at stage start.

    Returns:
        float: Elapsed milliseconds, rounded to 2 decimal places.
    """
    return round((time.perf_counter() - start) * 1000, 2)


def _apply_rrf(
    dense_results: list[SearchResult],
    sparse_results: list[BM25Result],
    rrf_k: int,
) -> dict[str, float]:
    """Compute Reciprocal Rank Fusion scores for all candidates.

    Args:
        dense_results: Results from the vector store (ranked 1-based).
        sparse_results: Results from BM25 (ranked 1-based).
        rrf_k: RRF smoothing constant (default 60).

    Returns:
        dict: Mapping chunk_id (str) → RRF score.
    """
    scores: dict[str, float] = {}
    for r in dense_results:
        key = str(r.chunk_id)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + r.rank)
    for r in sparse_results:
        scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (rrf_k + r.rank)
    return scores


def _assemble_final(
    rrf_scores: dict[str, float],
    result_map: dict[str, SearchResult],
    final_k: int,
) -> list[SearchResult]:
    """Sort by RRF score, take top-k, assign sequential ranks.

    Args:
        rrf_scores: chunk_id → RRF score mapping.
        result_map: chunk_id → SearchResult with full content.
        final_k: Maximum number of results to return.

    Returns:
        list[SearchResult]: Top-k results, rank-assigned.
    """
    ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
    final: list[SearchResult] = []
    rank = 1
    for cid in ranked_ids:
        if cid not in result_map:
            continue
        final.append(
            dataclasses.replace(result_map[cid], score=rrf_scores[cid], rank=rank)
        )
        rank += 1
        if rank > final_k:
            break
    return final


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """Fuses dense (vector) and sparse (BM25) results via Reciprocal Rank Fusion.

    Args:
        embedder: Embedding model used to encode the query.
        vector_store: Primary vector store (pgvector or Chroma).
        bm25_store: BM25 keyword index.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_store: VectorStore,
        bm25_store: BM25Store,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_store = bm25_store

    async def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Execute hybrid retrieval and return RRF-fused results.

        Args:
            query: Natural language query string.
            filters: Optional metadata pre-filter applied to both dense and
                     sparse search, e.g. ``{"source_type": "pdf"}``.

        Returns:
            list[SearchResult]: Top-k results ordered by RRF score (desc).

        Raises:
            RetrievalError: If both dense and sparse search fail.
        """
        settings = get_settings()
        k_dense = settings.retrieval.top_k_dense * 2
        k_sparse = settings.retrieval.top_k_sparse * 2
        final_k = settings.retrieval.top_k_dense
        rrf_k = settings.retrieval.rrf_k

        timings: dict[str, float] = {}

        query_vec = await self._embed_query(query, timings)
        dense_results = await self._dense_search(query_vec, k_dense, filters, timings)
        sparse_results = self._sparse_search(query, k_sparse, timings)

        if not dense_results and not sparse_results:
            raise RetrievalError.both_searches_empty()

        t = time.perf_counter()
        rrf_scores = _apply_rrf(dense_results, sparse_results, rrf_k)
        timings["rrf_ms"] = _elapsed_ms(t)

        result_map: dict[str, SearchResult] = {str(r.chunk_id): r for r in dense_results}

        t = time.perf_counter()
        bm25_only = [cid for cid in rrf_scores if cid not in result_map]
        if bm25_only:
            result_map.update(await self._fetch_chunks_by_ids(bm25_only))
        timings["fetch_missing_ms"] = _elapsed_ms(t)

        final = _assemble_final(rrf_scores, result_map, final_k)

        logger.info(
            "hybrid_retrieval_complete",
            query_preview=query[:80],
            dense_candidates=len(dense_results),
            sparse_candidates=len(sparse_results),
            fused_returned=len(final),
            filters=filters,
            **timings,
        )
        return final

    # ------------------------------------------------------------------
    # Stage helpers
    # ------------------------------------------------------------------

    async def _embed_query(
        self, query: str, timings: dict[str, float]
    ) -> list[float]:
        """Embed the query string and record latency.

        Args:
            query: Raw query text.
            timings: Dict to append ``embed_ms`` to.

        Returns:
            list[float]: Query embedding vector.

        Raises:
            RetrievalError: If the embedding call fails.
        """
        t = time.perf_counter()
        try:
            vec = await self._embedder.embed_query(query)
        except (RuntimeError, ValueError, OSError) as exc:
            raise RetrievalError.embedding_failed(exc) from exc
        timings["embed_ms"] = _elapsed_ms(t)
        return vec

    async def _dense_search(
        self,
        query_vec: list[float],
        k: int,
        filters: dict[str, Any] | None,
        timings: dict[str, float],
    ) -> list[SearchResult]:
        """Run dense vector search, returning empty list on failure.

        Args:
            query_vec: Query embedding vector.
            k: Number of candidates to request.
            filters: Metadata pre-filters.
            timings: Dict to append ``dense_ms`` to.

        Returns:
            list[SearchResult]: Dense candidates (empty on error).
        """
        t = time.perf_counter()
        try:
            results = await self._vector_store.similarity_search(query_vec, k, filters)
        except VectorStoreError as exc:
            logger.warning("dense_search_failed", error=str(exc))
            results = []
        timings["dense_ms"] = _elapsed_ms(t)
        return results

    def _sparse_search(
        self,
        query: str,
        k: int,
        timings: dict[str, float],
    ) -> list[BM25Result]:
        """Run BM25 sparse search, returning empty list on failure.

        Args:
            query: Raw query text.
            k: Number of candidates to request.
            timings: Dict to append ``sparse_ms`` to.

        Returns:
            list[BM25Result]: Sparse candidates (empty on error).
        """
        t = time.perf_counter()
        try:
            results = self._bm25_store.search(query, k)
        except BM25StoreError as exc:
            logger.warning("sparse_search_failed", error=str(exc))
            results = []
        timings["sparse_ms"] = _elapsed_ms(t)
        return results

    async def _fetch_chunks_by_ids(
        self, chunk_ids: list[str]
    ) -> dict[str, SearchResult]:
        """Batch-fetch full chunk rows for BM25-only candidates.

        Called only for chunk IDs that appeared in BM25 results but not in
        the dense search results. In practice this is 0–5 items per query.

        Args:
            chunk_ids: List of chunk UUID strings.

        Returns:
            dict: Mapping of chunk_id string → SearchResult.
        """
        try:
            parsed_ids = [uuid.UUID(cid) for cid in chunk_ids]
        except ValueError:
            return {}

        async with _session() as session:
            rows = (
                await session.execute(select(Chunk).where(Chunk.id.in_(parsed_ids)))
            ).scalars().all()

        return {
            str(chunk.id): SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                content=chunk.content,
                metadata=chunk.metadata_,
                score=0.0,
                rank=0,
            )
            for chunk in rows
        }
