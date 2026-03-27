"""
Unit tests for kb_rag/embeddings/cache.py.

Redis is mocked — no live Redis required.
"""

from __future__ import annotations

import struct
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.embeddings.cache import (
    EmbeddingCache,
    _bytes_to_vector,
    _cache_key,
    _vector_to_bytes,
)


# =============================================================================
# Serialisation helpers
# =============================================================================


def test_vector_roundtrip() -> None:
    """Vector → bytes → vector must be lossless."""
    original = [0.1, -0.5, 0.9, 0.0, 1.0]
    restored = _bytes_to_vector(_vector_to_bytes(original))
    assert len(restored) == len(original)
    for a, b in zip(original, restored):
        assert abs(a - b) < 1e-6


def test_bytes_length_is_4_per_float() -> None:
    vec = [1.0, 2.0, 3.0]
    assert len(_vector_to_bytes(vec)) == 12  # 3 × 4 bytes


# =============================================================================
# Cache key
# =============================================================================


def test_cache_key_includes_prefix() -> None:
    key = _cache_key("hello", "text-embedding-3-large")
    assert key.startswith("kb-rag:embed:")


def test_cache_key_differs_by_model() -> None:
    k1 = _cache_key("hello", "model-a")
    k2 = _cache_key("hello", "model-b")
    assert k1 != k2


def test_cache_key_differs_by_text() -> None:
    k1 = _cache_key("text one", "model")
    k2 = _cache_key("text two", "model")
    assert k1 != k2


def test_cache_key_is_deterministic() -> None:
    assert _cache_key("abc", "m") == _cache_key("abc", "m")


# =============================================================================
# EmbeddingCache.get / set
# =============================================================================


class TestEmbeddingCacheGetSet:
    def _make_cache(self) -> tuple[EmbeddingCache, MagicMock]:
        redis = MagicMock()
        redis.get = AsyncMock(return_value=None)
        redis.set = AsyncMock()
        cache = EmbeddingCache(redis_client=redis, model_name="test-model")
        return cache, redis

    @pytest.mark.asyncio
    async def test_get_returns_none_on_miss(self) -> None:
        cache, _ = self._make_cache()
        result = await cache.get("some text")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_returns_vector_on_hit(self) -> None:
        cache, redis = self._make_cache()
        vec = [0.1, 0.2, 0.3]
        redis.get = AsyncMock(return_value=_vector_to_bytes(vec))

        result = await cache.get("some text")
        assert result is not None
        assert len(result) == 3
        assert abs(result[0] - 0.1) < 1e-6

    @pytest.mark.asyncio
    async def test_set_calls_redis_set_with_ttl(self) -> None:
        cache, redis = self._make_cache()
        await cache.set("text", [0.5, 0.6])
        redis.set.assert_called_once()
        # Third positional/keyword arg should be ex (TTL)
        call_kwargs = redis.set.call_args
        assert call_kwargs.kwargs.get("ex") == 30 * 24 * 60 * 60


# =============================================================================
# EmbeddingCache.get_many / set_many
# =============================================================================


class TestEmbeddingCacheBatch:
    def _make_pipeline_redis(self, values: list[bytes | None]) -> MagicMock:
        redis = MagicMock()
        pipe = MagicMock()
        pipe.get = MagicMock(return_value=pipe)
        pipe.set = MagicMock(return_value=pipe)
        pipe.execute = AsyncMock(return_value=values)
        redis.pipeline = MagicMock(return_value=pipe)
        return redis

    @pytest.mark.asyncio
    async def test_get_many_partial_hits(self) -> None:
        vec = [1.0, 2.0]
        redis = self._make_pipeline_redis([_vector_to_bytes(vec), None])
        cache = EmbeddingCache(redis_client=redis, model_name="m")

        result = await cache.get_many(["hit_text", "miss_text"])
        assert result["hit_text"] is not None
        assert result["miss_text"] is None

    @pytest.mark.asyncio
    async def test_get_many_empty_input(self) -> None:
        redis = MagicMock()
        cache = EmbeddingCache(redis_client=redis, model_name="m")
        result = await cache.get_many([])
        assert result == {}

    @pytest.mark.asyncio
    async def test_hit_rate_computed_correctly(self) -> None:
        vec = [0.1]
        redis = self._make_pipeline_redis([_vector_to_bytes(vec), None, _vector_to_bytes(vec)])
        cache = EmbeddingCache(redis_client=redis, model_name="m")

        await cache.get_many(["a", "b", "c"])
        # 2 hits out of 3 = 0.666...
        assert abs(cache.hit_rate - 2 / 3) < 0.01
