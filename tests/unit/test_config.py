"""
Unit tests for kb_rag/config.py.

Runs fully offline — no database, Redis, or external API calls.
Validates: env var loading, Pydantic validators, computed DSN properties,
and the get_settings() singleton behaviour.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from kb_rag.config import (
    DatabaseSettings,
    EmbeddingProvider,
    EmbeddingSettings,
    GuardrailSettings,
    LLMProvider,
    LLMSettings,
    RedisSettings,
    RetrievalSettings,
    Settings,
    get_settings,
)


class TestDatabaseSettings:
    """Tests for DatabaseSettings."""

    def test_default_values(self) -> None:
        """Default settings should load without any environment variables."""
        s = DatabaseSettings()
        assert s.host == "localhost"
        assert s.port == 5432
        assert s.user == "kbrag"

    def test_async_url_format(self) -> None:
        """async_url must use the asyncpg driver prefix."""
        s = DatabaseSettings(host="db", port=5433, user="u", password="p", db="mydb")
        assert s.async_url == "postgresql+asyncpg://u:p@db:5433/mydb"

    def test_sync_url_format(self) -> None:
        """sync_url must use the psycopg2 driver prefix."""
        s = DatabaseSettings(host="db", port=5433, user="u", password="p", db="mydb")
        assert s.sync_url == "postgresql+psycopg2://u:p@db:5433/mydb"

    def test_env_prefix_loading(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Settings must load from POSTGRES_* environment variables."""
        monkeypatch.setenv("POSTGRES_HOST", "custom-host")
        monkeypatch.setenv("POSTGRES_PORT", "9999")
        s = DatabaseSettings()
        assert s.host == "custom-host"
        assert s.port == 9999

    def test_invalid_port_raises(self) -> None:
        """Port values outside 1–65535 must raise ValidationError."""
        with pytest.raises(ValidationError):
            DatabaseSettings(port=0)
        with pytest.raises(ValidationError):
            DatabaseSettings(port=99999)


class TestRedisSettings:
    """Tests for RedisSettings."""

    def test_url_without_password(self) -> None:
        """URL must omit auth segment when password is None."""
        s = RedisSettings(host="redis-host", port=6380, password=None, db=1)
        assert s.url == "redis://redis-host:6380/1"

    def test_url_with_password(self) -> None:
        """URL must include :password@ when password is set."""
        s = RedisSettings(host="redis-host", port=6380, password="secret", db=0)
        assert s.url == "redis://:secret@redis-host:6380/0"

    def test_arq_settings_keys(self) -> None:
        """arq_settings must return a dict with the four expected keys."""
        arq = RedisSettings().arq_settings
        assert set(arq.keys()) == {"host", "port", "password", "database"}

    def test_invalid_db_index(self) -> None:
        """Redis DB index must be in 0–15."""
        with pytest.raises(ValidationError):
            RedisSettings(db=16)
        with pytest.raises(ValidationError):
            RedisSettings(db=-1)


class TestEmbeddingSettings:
    """Tests for EmbeddingSettings dimension and API-key validators."""

    def test_valid_openai_settings(self) -> None:
        """A fully valid OpenAI config must load without errors."""
        s = EmbeddingSettings(
            provider=EmbeddingProvider.OPENAI,
            model_name="text-embedding-3-large",
            dimensions=1536,
            openai_api_key="sk-test",
        )
        assert s.dimensions == 1536

    def test_dimensions_exceed_model_max_raises(self) -> None:
        """Requesting more dimensions than the model produces must raise."""
        with pytest.raises(ValidationError, match="3072"):
            EmbeddingSettings(
                provider=EmbeddingProvider.OPENAI,
                model_name="text-embedding-3-large",
                dimensions=4096,
                openai_api_key="sk-test",
            )

    def test_missing_openai_key_raises(self) -> None:
        """provider=openai without an API key must raise ValidationError."""
        with pytest.raises(ValidationError, match="EMBEDDING_OPENAI_API_KEY"):
            EmbeddingSettings(
                provider=EmbeddingProvider.OPENAI,
                model_name="text-embedding-3-large",
                dimensions=1536,
                openai_api_key=None,
            )

    def test_huggingface_no_openai_key_required(self) -> None:
        """HuggingFace provider must not require an OpenAI API key."""
        s = EmbeddingSettings(
            provider=EmbeddingProvider.HUGGINGFACE,
            model_name="BAAI/bge-large-en-v1.5",
            dimensions=1024,
            openai_api_key=None,
        )
        assert s.provider == EmbeddingProvider.HUGGINGFACE


class TestLLMSettings:
    """Tests for LLMSettings provider/API-key cross-validation."""

    def test_anthropic_requires_key(self) -> None:
        """provider=anthropic without key must raise."""
        with pytest.raises(ValidationError, match="LLM_ANTHROPIC_API_KEY"):
            LLMSettings(provider=LLMProvider.ANTHROPIC, anthropic_api_key=None, openai_api_key=None)

    def test_openai_requires_key(self) -> None:
        """provider=openai without key must raise."""
        with pytest.raises(ValidationError, match="LLM_OPENAI_API_KEY"):
            LLMSettings(provider=LLMProvider.OPENAI, openai_api_key=None, anthropic_api_key=None)

    def test_ollama_needs_no_api_key(self) -> None:
        """provider=ollama must not require any API key."""
        s = LLMSettings(provider=LLMProvider.OLLAMA, model="llama3", anthropic_api_key=None, openai_api_key=None)
        assert s.provider == LLMProvider.OLLAMA

    def test_temperature_bounds(self) -> None:
        """Temperature must be in [0.0, 2.0]."""
        with pytest.raises(ValidationError):
            LLMSettings(provider=LLMProvider.OLLAMA, temperature=2.5, anthropic_api_key=None, openai_api_key=None)


class TestRetrievalSettings:
    """Tests for RetrievalSettings cross-field validators."""

    def test_overlap_must_be_less_than_chunk_size(self) -> None:
        """chunk_overlap >= chunk_size must raise."""
        with pytest.raises(ValidationError, match="chunk_overlap"):
            RetrievalSettings(chunk_size=64, chunk_overlap=64)

    def test_rerank_top_n_exceeds_top_k_dense_raises(self) -> None:
        """rerank_top_n > top_k_dense must raise."""
        with pytest.raises(ValidationError, match="rerank_top_n"):
            RetrievalSettings(top_k_dense=5, rerank_top_n=10)

    def test_default_values_are_self_consistent(self) -> None:
        """Default retrieval settings must pass all validators."""
        s = RetrievalSettings()
        assert s.chunk_overlap < s.chunk_size
        assert s.rerank_top_n <= s.top_k_dense


class TestGuardrailSettings:
    """Tests for GuardrailSettings."""

    def test_threshold_out_of_range_raises(self) -> None:
        """Faithfulness threshold must be in [0.0, 1.0]."""
        with pytest.raises(ValidationError):
            GuardrailSettings(faithfulness_threshold=1.5)
        with pytest.raises(ValidationError):
            GuardrailSettings(faithfulness_threshold=-0.1)

    def test_defaults_match_spec(self) -> None:
        """Default thresholds should match the spec values."""
        s = GuardrailSettings()
        assert s.faithfulness_threshold == 0.85
        assert s.min_citation_coverage == 0.70


class TestSettingsSingleton:
    """Tests for the get_settings() singleton accessor."""

    def test_singleton_returns_same_instance(self) -> None:
        """Calling get_settings() twice must return the identical object."""
        get_settings.cache_clear()
        assert get_settings() is get_settings()

    def test_cache_clear_forces_new_instance(self) -> None:
        """After cache_clear(), get_settings() must construct a new instance."""
        get_settings.cache_clear()
        s1 = get_settings()
        get_settings.cache_clear()
        s2 = get_settings()
        assert s1 is not s2

    def test_environment_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """is_production / is_development must reflect the environment value."""
        s = Settings(environment="production")
        assert s.is_production is True
        assert s.is_development is False

    def test_all_sub_settings_accessible(self) -> None:
        """All sub-settings properties must be accessible without error."""
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "huggingface",
                "EMBEDDING_MODEL_NAME": "BAAI/bge-large-en-v1.5",
                "EMBEDDING_DIMENSIONS": "1024",
                "LLM_PROVIDER": "ollama",
            },
        ):
            s = Settings()
            _ = s.database
            _ = s.redis
            _ = s.retrieval
            _ = s.guardrails
            _ = s.chroma
            _ = s.llama_parse
            _ = s.api
            _ = s.watcher
