"""
Embedding model abstraction for kb-rag.

EmbedderFactory.get() returns the correct embedder based on settings:
  - OpenAI  → text-embedding-3-large (default 3072 dims, reducible to 1536
               via Matryoshka representation learning)
  - Local   → BAAI/bge-large-en-v1.5 via sentence-transformers

Both embedders:
  - Process texts in configurable batches (default 100) to respect API limits
    and avoid OOM on large ingestion jobs.
  - Integrate with EmbeddingCache to skip API calls for already-seen texts.
  - Retry failed API calls up to 3 times with exponential backoff (tenacity).
  - Are fully async — the HuggingFace model runs in a thread pool to avoid
    blocking the event loop.

Design: thin wrappers around LlamaIndex embedding classes so the rest of
the codebase is insulated from provider-specific SDKs.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import structlog
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from kb_rag.config import EmbeddingProvider, get_settings
from kb_rag.embeddings.cache import EmbeddingCache

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class EmbeddingError(Exception):
    """Raised when embedding generation fails after all retries."""


# ---------------------------------------------------------------------------
# Base embedder
# ---------------------------------------------------------------------------


class BaseEmbedder:
    """Abstract base for all embedding backends."""

    async def embed_texts(
        self,
        texts: list[str],
        cache: EmbeddingCache | None = None,
    ) -> list[list[float]]:
        """Embed a list of texts, using cache when available.

        Processes texts in batches of ``batch_size`` to respect rate limits.
        Cache hits are resolved first; only misses are sent to the model.

        Args:
            texts: Texts to embed.
            cache: Optional Redis-backed embedding cache.

        Returns:
            list[list[float]]: One embedding vector per input text,
                               in the same order as ``texts``.

        Raises:
            EmbeddingError: If the embedding backend fails.
        """
        if not texts:
            return []

        settings = get_settings()
        batch_size = settings.embedding.batch_size

        # ── Cache lookup ──────────────────────────────────────────────
        if cache is not None:
            cached = await cache.get_many(texts)
            miss_texts = [t for t in texts if cached[t] is None]
            miss_indices = [i for i, t in enumerate(texts) if cached[t] is None]
        else:
            miss_texts = texts
            miss_indices = list(range(len(texts)))
            cached = {t: None for t in texts}

        # ── Batch embed cache misses ──────────────────────────────────
        new_vectors: list[list[float]] = []
        for batch_start in range(0, len(miss_texts), batch_size):
            batch = miss_texts[batch_start : batch_start + batch_size]
            batch_vectors = await self._embed_batch(batch)
            new_vectors.extend(batch_vectors)

            logger.info(
                "embedding_batch_complete",
                batch_start=batch_start,
                batch_size=len(batch),
                total_misses=len(miss_texts),
            )

        # ── Populate cache with new results ──────────────────────────
        if cache is not None and new_vectors:
            await cache.set_many(list(zip(miss_texts, new_vectors)))

        # ── Assemble final output in original order ───────────────────
        miss_iter = iter(new_vectors)
        result: list[list[float]] = []
        for i, text in enumerate(texts):
            if i in set(miss_indices):
                result.append(next(miss_iter))
            else:
                result.append(cached[text])  # type: ignore[arg-type]

        logger.info(
            "embedding_complete",
            total=len(texts),
            cache_hits=len(texts) - len(miss_texts),
            api_calls=len(miss_texts),
            hit_rate=round((len(texts) - len(miss_texts)) / max(len(texts), 1), 3),
        )
        return result

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string (no cache — queries are ephemeral).

        Args:
            query: Query text to embed.

        Returns:
            list[float]: Query embedding vector.
        """
        vectors = await self._embed_batch([query])
        return vectors[0]

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a single batch. Override in subclasses.

        Args:
            texts: Batch of texts.

        Returns:
            list[list[float]]: Embedding vectors.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# OpenAI Embedder
# ---------------------------------------------------------------------------


class OpenAIEmbedder(BaseEmbedder):
    """Embeds texts using OpenAI's text-embedding-3-* models.

    Supports Matryoshka dimension reduction: set ``dimensions`` below the
    model's native output to get shorter vectors (saves storage and speeds
    up ANN search with minimal recall loss).

    Args:
        model_name: OpenAI embedding model identifier.
        dimensions: Target output dimensions (≤ model native dims).
        api_key: OpenAI API key.
    """

    def __init__(
        self,
        model_name: str,
        dimensions: int,
        api_key: str,
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._api_key = api_key
        self._model: Any | None = None

    def _get_model(self) -> Any:
        """Lazily initialise the LlamaIndex OpenAI embedding wrapper.

        Returns:
            OpenAIEmbedding: Configured embedding model.
        """
        if self._model is None:
            from llama_index.embeddings.openai import OpenAIEmbedding  # type: ignore[import]

            kwargs: dict[str, Any] = {
                "model": self._model_name,
                "api_key": self._api_key,
            }
            # Only pass dimensions for models that support Matryoshka reduction
            if "text-embedding-3" in self._model_name:
                kwargs["dimensions"] = self._dimensions

            self._model = OpenAIEmbedding(**kwargs)
        return self._model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Call OpenAI embedding API with retry.

        Args:
            texts: Batch of texts to embed.

        Returns:
            list[list[float]]: Embedding vectors.

        Raises:
            EmbeddingError: If all retries are exhausted.
        """
        try:
            model = self._get_model()
            vectors: list[list[float]] = await model.aget_text_embedding_batch(
                texts, show_progress=False
            )
            return vectors
        except Exception as exc:
            raise EmbeddingError(
                f"OpenAI embedding failed for batch of {len(texts)}: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# HuggingFace Embedder
# ---------------------------------------------------------------------------


class HuggingFaceEmbedder(BaseEmbedder):
    """Embeds texts using a local sentence-transformers model.

    The model runs in a thread pool (``asyncio.to_thread``) to avoid blocking
    the event loop during CPU-bound inference.

    Args:
        model_name: HuggingFace model name (e.g. ``BAAI/bge-large-en-v1.5``).
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any | None = None

    def _get_model(self) -> Any:
        """Lazily load the sentence-transformers model.

        Returns:
            HuggingFaceEmbedding: Configured embedding model.
        """
        if self._model is None:
            from llama_index.embeddings.huggingface import (  # type: ignore[import]
                HuggingFaceEmbedding,
            )

            self._model = HuggingFaceEmbedding(
                model_name=self._model_name,
                trust_remote_code=False,
            )
        return self._model

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Run inference in a thread pool to keep the event loop free.

        Args:
            texts: Batch of texts to embed.

        Returns:
            list[list[float]]: Embedding vectors.
        """
        model = self._get_model()
        vectors: list[list[float]] = await asyncio.to_thread(
            model.get_text_embedding_batch, texts
        )
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        """Embed a query using the query-specific instruction prefix.

        BGE models perform better when queries are prefixed with
        "Represent this sentence for searching relevant passages:".

        Args:
            query: Query string.

        Returns:
            list[float]: Query embedding vector.
        """
        model = self._get_model()
        vector: list[float] = await asyncio.to_thread(
            model.get_query_embedding, query
        )
        return vector


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class EmbedderFactory:
    """Creates the correct embedder from application settings."""

    @staticmethod
    def get() -> BaseEmbedder:
        """Return a configured embedder instance.

        Provider is selected from ``EMBEDDING_PROVIDER`` in settings.
        OpenAI requires ``EMBEDDING_OPENAI_API_KEY``.

        Returns:
            BaseEmbedder: The configured embedding backend.

        Raises:
            EmbeddingError: If the provider is unknown or misconfigured.
        """
        settings = get_settings()
        emb = settings.embedding

        if emb.provider == EmbeddingProvider.OPENAI:
            if not emb.openai_api_key:
                raise EmbeddingError(
                    "EMBEDDING_OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai"
                )
            logger.info(
                "embedder_created",
                provider="openai",
                model=emb.model_name,
                dimensions=emb.dimensions,
            )
            return OpenAIEmbedder(
                model_name=emb.model_name,
                dimensions=emb.dimensions,
                api_key=emb.openai_api_key,
            )

        if emb.provider == EmbeddingProvider.HUGGINGFACE:
            logger.info(
                "embedder_created",
                provider="huggingface",
                model=emb.model_name,
            )
            return HuggingFaceEmbedder(model_name=emb.model_name)

        raise EmbeddingError(f"Unknown embedding provider: {emb.provider}")
