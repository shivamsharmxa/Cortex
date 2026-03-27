"""
Redis-backed embedding cache for kb-rag.

Cache key: SHA-256(text + model_name) — deterministic, collision-resistant.
TTL: 30 days. Cached as raw bytes (numpy float32 array → bytes).

Why cache embeddings?
    Embedding API calls are the dominant cost in a RAG pipeline at scale.
    Documents are re-ingested frequently (file watcher, webhooks). Caching
    means unchanged chunks don't trigger paid API calls on re-ingestion.

Hit-rate is logged on every call so you can monitor cache effectiveness
in Grafana/CloudWatch without adding a separate metrics layer.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# 30 days in seconds
_TTL_SECONDS = 30 * 24 * 60 * 60

# Redis key namespace
_KEY_PREFIX = "kb-rag:embed:"


def _cache_key(text: str, model_name: str) -> str:
    """Build a deterministic Redis key for a (text, model) pair.

    Args:
        text: The text to embed.
        model_name: Model identifier (included so cached embeddings are
                    invalidated automatically when the model changes).

    Returns:
        str: Redis key string of the form ``kb-rag:embed:<sha256>``.
    """
    payload = f"{model_name}::{text}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return f"{_KEY_PREFIX}{digest}"


def _vector_to_bytes(vector: list[float]) -> bytes:
    """Serialise a float list to compact binary (4 bytes × N floats).

    Args:
        vector: Embedding vector.

    Returns:
        bytes: Little-endian float32 byte string.
    """
    return struct.pack(f"<{len(vector)}f", *vector)


def _bytes_to_vector(data: bytes) -> list[float]:
    """Deserialise compact binary back to a float list.

    Args:
        data: Little-endian float32 byte string.

    Returns:
        list[float]: Embedding vector.
    """
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data))


class EmbeddingCache:
    """Redis-backed cache for embedding vectors.

    Args:
        redis_client: An async Redis client instance (``redis.asyncio.Redis``).
        model_name: Embedding model identifier embedded in the cache key.
    """

    def __init__(self, redis_client: Any, model_name: str) -> None:
        self._redis = redis_client
        self._model_name = model_name
        self._hits = 0
        self._misses = 0

    async def get(self, text: str) -> list[float] | None:
        """Retrieve a cached embedding vector.

        Args:
            text: The text whose embedding is requested.

        Returns:
            list[float] | None: Cached vector, or None on cache miss.
        """
        key = _cache_key(text, self._model_name)
        data: bytes | None = await self._redis.get(key)

        if data is not None:
            self._hits += 1
            logger.debug("embedding_cache_hit", key=key[:20] + "...")
            return _bytes_to_vector(data)

        self._misses += 1
        logger.debug("embedding_cache_miss", key=key[:20] + "...")
        return None

    async def set(self, text: str, vector: list[float]) -> None:
        """Store an embedding vector in the cache.

        Args:
            text: The original text that was embedded.
            vector: The embedding vector to cache.
        """
        key = _cache_key(text, self._model_name)
        await self._redis.set(key, _vector_to_bytes(vector), ex=_TTL_SECONDS)

    async def get_many(self, texts: list[str]) -> dict[str, list[float] | None]:
        """Batch retrieve cached embeddings using Redis pipelining.

        Args:
            texts: List of texts to look up.

        Returns:
            dict: Mapping of text → vector (None if not cached).
        """
        if not texts:
            return {}

        keys = [_cache_key(t, self._model_name) for t in texts]
        # Use pipeline for O(1) round-trips regardless of batch size
        pipe = self._redis.pipeline()
        for key in keys:
            pipe.get(key)
        raw_results: list[bytes | None] = await pipe.execute()

        result: dict[str, list[float] | None] = {}
        hits = 0
        for text, data in zip(texts, raw_results):
            if data is not None:
                result[text] = _bytes_to_vector(data)
                hits += 1
            else:
                result[text] = None

        self._hits += hits
        self._misses += len(texts) - hits

        logger.info(
            "embedding_cache_batch_lookup",
            total=len(texts),
            hits=hits,
            misses=len(texts) - hits,
            hit_rate=round(hits / max(len(texts), 1), 3),
        )
        return result

    async def set_many(self, text_vector_pairs: list[tuple[str, list[float]]]) -> None:
        """Batch store embedding vectors using Redis pipelining.

        Args:
            text_vector_pairs: List of (text, vector) tuples to store.
        """
        if not text_vector_pairs:
            return

        pipe = self._redis.pipeline()
        for text, vector in text_vector_pairs:
            key = _cache_key(text, self._model_name)
            pipe.set(key, _vector_to_bytes(vector), ex=_TTL_SECONDS)
        await pipe.execute()

    @property
    def hit_rate(self) -> float:
        """Current session cache hit rate (0.0–1.0).

        Returns:
            float: Ratio of hits to total lookups since instantiation.
        """
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0
