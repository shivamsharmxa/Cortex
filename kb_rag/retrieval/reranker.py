"""
Cross-encoder reranker for kb-rag.

Strategy: Cohere Rerank API (cloud) → local cross-encoder fallback.
Cohere is used when ``RETRIEVAL_COHERE_API_KEY`` is set; otherwise a
local ``cross-encoder/ms-marco-MiniLM-L-6-v2`` model is loaded on first use.

Cache
-----
Rerank results are cached in Redis for 10 minutes keyed by
SHA-256(query + sorted(chunk_ids)). This avoids redundant LLM/model calls
when the same query + same candidate set is seen within the cache window
(common in multi-turn conversations).

Latency note
    Cohere Rerank typically adds 100–300 ms per call.
    The local cross-encoder adds 50–200 ms depending on hardware.
    Both are acceptable given that reranking happens once per query on a
    small candidate set (≤ 40 items).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from typing import Any

import structlog

from kb_rag.config import get_settings
from kb_rag.storage.vector_store import SearchResult

logger = structlog.get_logger(__name__)

# Redis TTL for cached rerank results — 10 minutes
_RERANK_CACHE_TTL = 10 * 60
_CACHE_KEY_PREFIX = "kb-rag:rerank:"


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class RerankerError(Exception):
    """Raised when all reranking strategies fail."""


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def _rerank_cache_key(query: str, chunk_ids: list[str]) -> str:
    """Build a deterministic Redis key for a (query, candidate-set) pair.

    Args:
        query: Query string.
        chunk_ids: Candidate chunk IDs (order-independent).

    Returns:
        str: Redis key string.
    """
    sorted_ids = ",".join(sorted(chunk_ids))
    payload = f"{query}|{sorted_ids}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return f"{_CACHE_KEY_PREFIX}{digest}"


# ---------------------------------------------------------------------------
# Base reranker
# ---------------------------------------------------------------------------


class BaseReranker:
    """Abstract base for reranking backends."""

    async def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int,
        redis_client: Any | None = None,
    ) -> list[SearchResult]:
        """Rerank search results and return the top-n.

        Args:
            query: Original query string.
            results: Candidate results from the hybrid retriever.
            top_n: Number of results to return after reranking.
            redis_client: Optional Redis client for result caching.

        Returns:
            list[SearchResult]: Reranked top-n results with updated scores/ranks.
        """
        if not results:
            return []

        # ── Cache lookup ──────────────────────────────────────────────
        chunk_ids = [str(r.chunk_id) for r in results]
        cache_key = _rerank_cache_key(query, chunk_ids)

        if redis_client is not None:
            cached = await redis_client.get(cache_key)
            if cached is not None:
                try:
                    order = json.loads(cached)  # list of (chunk_id, score)
                    id_to_result = {str(r.chunk_id): r for r in results}
                    reranked: list[SearchResult] = []
                    for rank, (cid, score) in enumerate(order[:top_n], start=1):
                        if cid in id_to_result:
                            reranked.append(
                                import_replace(id_to_result[cid], score=score, rank=rank)
                            )
                    if reranked:
                        logger.info("rerank_cache_hit", key=cache_key[:20] + "...")
                        return reranked
                except Exception:
                    pass  # Corrupted cache entry — fall through to model call

        # ── Rerank via model ──────────────────────────────────────────
        t = time.perf_counter()
        reranked = await self._rerank_impl(query, results, top_n)
        elapsed_ms = round((time.perf_counter() - t) * 1000, 2)

        logger.info(
            "rerank_complete",
            backend=self.__class__.__name__,
            input_count=len(results),
            output_count=len(reranked),
            latency_ms=elapsed_ms,
        )

        # ── Persist to cache ──────────────────────────────────────────
        if redis_client is not None and reranked:
            order = [[str(r.chunk_id), r.score] for r in reranked]
            await redis_client.set(cache_key, json.dumps(order), ex=_RERANK_CACHE_TTL)

        return reranked

    async def _rerank_impl(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int,
    ) -> list[SearchResult]:
        """Perform the actual reranking. Override in subclasses.

        Args:
            query: Query string.
            results: Candidate results.
            top_n: Number to return.

        Returns:
            list[SearchResult]: Reranked results.
        """
        raise NotImplementedError


def import_replace(result: SearchResult, **changes: Any) -> SearchResult:
    """Create a copy of a SearchResult with updated fields.

    Thin wrapper around dataclasses.replace to avoid circular imports.

    Args:
        result: Original SearchResult.
        **changes: Fields to override.

    Returns:
        SearchResult: New SearchResult with applied changes.
    """
    import dataclasses

    return dataclasses.replace(result, **changes)


# ---------------------------------------------------------------------------
# Cohere Reranker
# ---------------------------------------------------------------------------


class CohereReranker(BaseReranker):
    """Reranker using the Cohere Rerank API.

    Args:
        api_key: Cohere API key.
        model: Cohere rerank model identifier.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily initialise the Cohere async client.

        Returns:
            cohere.AsyncClient: Configured client.
        """
        if self._client is None:
            import cohere  # type: ignore[import]

            self._client = cohere.AsyncClient(api_key=self._api_key)
        return self._client

    async def _rerank_impl(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int,
    ) -> list[SearchResult]:
        """Call the Cohere Rerank endpoint.

        Args:
            query: Query string.
            results: Candidate results.
            top_n: Number to return.

        Returns:
            list[SearchResult]: Reranked results.

        Raises:
            RerankerError: If the Cohere API call fails.
        """
        client = self._get_client()
        documents = [r.content for r in results]

        try:
            response = await client.rerank(
                model=self._model,
                query=query,
                documents=documents,
                top_n=top_n,
                return_documents=False,
            )
        except Exception as exc:
            raise RerankerError(f"Cohere rerank failed: {exc}") from exc

        reranked: list[SearchResult] = []
        for rank, hit in enumerate(response.results, start=1):
            original = results[hit.index]
            reranked.append(
                import_replace(original, score=float(hit.relevance_score), rank=rank)
            )

        return reranked


# ---------------------------------------------------------------------------
# Cross-Encoder Reranker (local fallback)
# ---------------------------------------------------------------------------


class CrossEncoderReranker(BaseReranker):
    """Local cross-encoder reranker using sentence-transformers.

    Runs inference in a thread pool (``asyncio.to_thread``) so the
    event loop is not blocked during CPU-bound model inference.

    Args:
        model_name: HuggingFace model ID for the cross-encoder.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        """Lazily load the CrossEncoder model.

        Returns:
            CrossEncoder: Loaded sentence-transformers cross-encoder.
        """
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore[import]

            self._model = CrossEncoder(self._model_name)
            logger.info("cross_encoder_loaded", model=self._model_name)
        return self._model

    def _score_pairs(
        self, query: str, documents: list[str]
    ) -> list[float]:
        """Score (query, document) pairs synchronously.

        Args:
            query: Query string.
            documents: List of document texts.

        Returns:
            list[float]: Relevance scores, one per document.
        """
        model = self._get_model()
        pairs = [[query, doc] for doc in documents]
        scores: list[float] = model.predict(pairs).tolist()
        return scores

    async def _rerank_impl(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int,
    ) -> list[SearchResult]:
        """Score all candidates and return top-n by cross-encoder score.

        Args:
            query: Query string.
            results: Candidate results.
            top_n: Number to return.

        Returns:
            list[SearchResult]: Reranked top-n results.
        """
        documents = [r.content for r in results]
        scores = await asyncio.to_thread(self._score_pairs, query, documents)

        # Sort results by score descending
        scored = sorted(
            zip(results, scores), key=lambda x: x[1], reverse=True
        )

        reranked: list[SearchResult] = []
        for rank, (result, score) in enumerate(scored[:top_n], start=1):
            reranked.append(import_replace(result, score=float(score), rank=rank))

        return reranked


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class RerankerFactory:
    """Creates the correct reranker from application settings."""

    @staticmethod
    def get() -> BaseReranker:
        """Return a configured reranker instance.

        Uses Cohere if ``RETRIEVAL_COHERE_API_KEY`` is set, otherwise
        falls back to the local cross-encoder.

        Returns:
            BaseReranker: The configured reranking backend.
        """
        settings = get_settings()
        ret = settings.retrieval

        if ret.cohere_api_key:
            logger.info(
                "reranker_created",
                backend="cohere",
                model=ret.cohere_rerank_model,
            )
            return CohereReranker(
                api_key=ret.cohere_api_key,
                model=ret.cohere_rerank_model,
            )

        logger.info(
            "reranker_created",
            backend="cross_encoder",
            model=ret.cross_encoder_model,
        )
        return CrossEncoderReranker(model_name=ret.cross_encoder_model)
