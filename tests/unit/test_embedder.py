"""
Unit tests for kb_rag/embeddings/embedder.py.

OpenAI and HuggingFace model calls are mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.embeddings.embedder import (
    EmbeddingError,
    EmbedderFactory,
    HuggingFaceEmbedder,
    OpenAIEmbedder,
)


# =============================================================================
# OpenAIEmbedder
# =============================================================================


class TestOpenAIEmbedder:
    @pytest.mark.asyncio
    async def test_embed_batch_returns_vectors(self) -> None:
        embedder = OpenAIEmbedder(
            model_name="text-embedding-3-large",
            dimensions=1536,
            api_key="sk-test",
        )
        fake_vectors = [[0.1] * 1536, [0.2] * 1536]

        mock_model = MagicMock()
        mock_model.aget_text_embedding_batch = AsyncMock(return_value=fake_vectors)
        embedder._model = mock_model

        result = await embedder._embed_batch(["text a", "text b"])
        assert len(result) == 2
        assert len(result[0]) == 1536

    @pytest.mark.asyncio
    async def test_embed_texts_uses_cache(self) -> None:
        """Cache hits must not call the model."""
        embedder = OpenAIEmbedder(
            model_name="text-embedding-3-large",
            dimensions=1536,
            api_key="sk-test",
        )
        mock_model = MagicMock()
        mock_model.aget_text_embedding_batch = AsyncMock(return_value=[[0.1] * 1536])
        embedder._model = mock_model

        mock_cache = MagicMock()
        mock_cache.get_many = AsyncMock(
            return_value={"text a": [0.5] * 1536, "text b": None}
        )
        mock_cache.set_many = AsyncMock()

        with patch("kb_rag.embeddings.embedder.get_settings") as ms:
            ms.return_value.embedding.batch_size = 100
            result = await embedder.embed_texts(["text a", "text b"], cache=mock_cache)

        # Should only call API for "text b" (cache miss)
        mock_model.aget_text_embedding_batch.assert_called_once_with(
            ["text b"], show_progress=False
        )
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_embed_query_returns_single_vector(self) -> None:
        embedder = OpenAIEmbedder("text-embedding-3-large", 1536, "sk-test")
        mock_model = MagicMock()
        mock_model.aget_text_embedding_batch = AsyncMock(return_value=[[0.3] * 1536])
        embedder._model = mock_model

        vec = await embedder.embed_query("what is RAG?")
        assert len(vec) == 1536

    @pytest.mark.asyncio
    async def test_embed_batch_wraps_exception_as_embedding_error(self) -> None:
        embedder = OpenAIEmbedder("text-embedding-3-large", 1536, "sk-test")
        mock_model = MagicMock()
        mock_model.aget_text_embedding_batch = AsyncMock(side_effect=RuntimeError("API error"))
        embedder._model = mock_model

        with pytest.raises(EmbeddingError, match="OpenAI embedding failed"):
            await embedder._embed_batch(["text"])


# =============================================================================
# HuggingFaceEmbedder
# =============================================================================


class TestHuggingFaceEmbedder:
    @pytest.mark.asyncio
    async def test_embed_batch_runs_in_thread(self) -> None:
        embedder = HuggingFaceEmbedder("BAAI/bge-large-en-v1.5")
        fake_vectors = [[0.1] * 1024, [0.2] * 1024]

        mock_model = MagicMock()
        mock_model.get_text_embedding_batch = MagicMock(return_value=fake_vectors)
        embedder._model = mock_model

        result = await embedder._embed_batch(["text a", "text b"])
        assert len(result) == 2
        assert len(result[0]) == 1024

    @pytest.mark.asyncio
    async def test_embed_query_calls_get_query_embedding(self) -> None:
        embedder = HuggingFaceEmbedder("BAAI/bge-large-en-v1.5")
        mock_model = MagicMock()
        mock_model.get_query_embedding = MagicMock(return_value=[0.5] * 1024)
        embedder._model = mock_model

        vec = await embedder.embed_query("query text")
        assert len(vec) == 1024
        mock_model.get_query_embedding.assert_called_once_with("query text")


# =============================================================================
# EmbedderFactory
# =============================================================================


class TestEmbedderFactory:
    def test_returns_openai_embedder_when_configured(self) -> None:
        with patch("kb_rag.embeddings.embedder.get_settings") as ms:
            from kb_rag.config import EmbeddingProvider
            ms.return_value.embedding.provider = EmbeddingProvider.OPENAI
            ms.return_value.embedding.model_name = "text-embedding-3-large"
            ms.return_value.embedding.dimensions = 1536
            ms.return_value.embedding.openai_api_key = "sk-test"

            embedder = EmbedderFactory.get()
            assert isinstance(embedder, OpenAIEmbedder)

    def test_returns_hf_embedder_when_configured(self) -> None:
        with patch("kb_rag.embeddings.embedder.get_settings") as ms:
            from kb_rag.config import EmbeddingProvider
            ms.return_value.embedding.provider = EmbeddingProvider.HUGGINGFACE
            ms.return_value.embedding.model_name = "BAAI/bge-large-en-v1.5"
            ms.return_value.embedding.openai_api_key = None

            embedder = EmbedderFactory.get()
            assert isinstance(embedder, HuggingFaceEmbedder)

    def test_raises_on_missing_openai_key(self) -> None:
        with patch("kb_rag.embeddings.embedder.get_settings") as ms:
            from kb_rag.config import EmbeddingProvider
            ms.return_value.embedding.provider = EmbeddingProvider.OPENAI
            ms.return_value.embedding.openai_api_key = None

            with pytest.raises(EmbeddingError, match="EMBEDDING_OPENAI_API_KEY"):
                EmbedderFactory.get()
