"""
Configuration management for kb-rag.

Uses pydantic-settings v2 to load all configuration from environment variables
and an optional .env file. Settings are grouped by concern; each group owns a
dedicated env-prefix so that the top-level namespace stays clean.

Usage
-----
    from kb_rag.config import get_settings

    settings = get_settings()
    db_url = settings.database.async_url

Call ``get_settings.cache_clear()`` in tests to force a fresh load.
"""

from __future__ import annotations

import functools
from enum import Enum
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class EmbeddingProvider(str, Enum):
    """Supported embedding backend providers."""

    OPENAI = "openai"
    HUGGINGFACE = "huggingface"


class LLMProvider(str, Enum):
    """Supported LLM backend providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"


class ChunkerStrategy(str, Enum):
    """Available document chunking strategies."""

    SEMANTIC = "semantic"
    SENTENCE_WINDOW = "sentence_window"


# Mapping of known model names to their maximum output dimensions.
# Used to validate that requested dimensions are achievable.
_EMBEDDING_DIMS: dict[str, int] = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-ada-002": 1536,
    "BAAI/bge-large-en-v1.5": 1024,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
}


# ---------------------------------------------------------------------------
# Settings groups
# ---------------------------------------------------------------------------


class DatabaseSettings(BaseSettings):
    """PostgreSQL connection and pool settings."""

    model_config = SettingsConfigDict(
        env_prefix="POSTGRES_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(default="localhost", description="PostgreSQL host")
    port: int = Field(default=5432, ge=1, le=65535, description="PostgreSQL port")
    user: str = Field(default="kbrag", description="PostgreSQL role / user")
    password: str = Field(default="kbragpassword", description="PostgreSQL password")
    db: str = Field(default="kbrag", description="PostgreSQL database name")
    pool_size: int = Field(default=10, ge=1, le=100, description="Async connection pool size")
    max_overflow: int = Field(default=20, ge=0, le=100, description="Extra connections beyond pool_size")
    echo_sql: bool = Field(default=False, description="Echo all SQL to stdout (debugging only)")

    @property
    def async_url(self) -> str:
        """Async SQLAlchemy DSN using the asyncpg driver.

        Returns:
            str: Full DSN string suitable for create_async_engine().
        """
        return (
            f"postgresql+asyncpg://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.db}"
        )

    @property
    def sync_url(self) -> str:
        """Sync SQLAlchemy DSN using the psycopg2 driver (Alembic only).

        Returns:
            str: Full DSN string suitable for create_engine().
        """
        return (
            f"postgresql+psycopg2://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.db}"
        )


class RedisSettings(BaseSettings):
    """Redis connection and pool settings."""

    model_config = SettingsConfigDict(
        env_prefix="REDIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(default="localhost", description="Redis host")
    port: int = Field(default=6379, ge=1, le=65535, description="Redis port")
    password: str | None = Field(default=None, description="Redis AUTH password (optional)")
    db: int = Field(default=0, ge=0, le=15, description="Redis logical database index")
    max_connections: int = Field(default=20, ge=1, le=200, description="Max connection pool size")

    @property
    def url(self) -> str:
        """Redis connection URL.

        Returns:
            str: redis://[:password@]host:port/db
        """
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"

    @property
    def arq_settings(self) -> dict[str, object]:
        """ARQ-compatible Redis settings dict.

        Returns:
            dict: kwargs for arq.connections.RedisSettings.
        """
        return {
            "host": self.host,
            "port": self.port,
            "password": self.password,
            "database": self.db,
        }


class EmbeddingSettings(BaseSettings):
    """Embedding model selection, dimensions, and batching settings."""

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    provider: EmbeddingProvider = Field(
        default=EmbeddingProvider.OPENAI,
        description="Embedding provider: 'openai' or 'huggingface'",
    )
    model_name: str = Field(
        default="text-embedding-3-large",
        description="Model identifier passed to the embedding provider",
    )
    dimensions: int = Field(
        default=1536,
        ge=64,
        le=3072,
        description=(
            "Output vector dimensions. For OpenAI text-embedding-3-* models this "
            "triggers Matryoshka dimension reduction. Must not exceed model maximum."
        ),
    )
    batch_size: int = Field(default=100, ge=1, le=2048, description="Texts per embedding API call")
    openai_api_key: str | None = Field(
        default=None,
        description="OpenAI API key (required when provider=openai)",
    )

    @field_validator("dimensions")
    @classmethod
    def dimensions_must_be_positive(cls, v: int) -> int:
        """Validate dimensions are positive.

        Args:
            v: The requested dimension count.

        Returns:
            int: The validated dimension count.

        Raises:
            ValueError: If dimensions are not positive.
        """
        if v <= 0:
            raise ValueError(f"dimensions must be positive; got {v}")
        return v

    @model_validator(mode="after")
    def check_dimensions_vs_model(self) -> "EmbeddingSettings":
        """Ensure requested dimensions do not exceed the model's maximum output.

        Returns:
            EmbeddingSettings: Self, after validation.

        Raises:
            ValueError: If dimensions exceed model's known maximum.
        """
        known_max = _EMBEDDING_DIMS.get(self.model_name)
        if known_max is not None and self.dimensions > known_max:
            raise ValueError(
                f"Model '{self.model_name}' produces at most {known_max}-dim vectors; "
                f"cannot request {self.dimensions} dimensions. "
                f"Set EMBEDDING_DIMENSIONS <= {known_max}."
            )
        return self

    @model_validator(mode="after")
    def check_openai_key_when_needed(self) -> "EmbeddingSettings":
        """Ensure an OpenAI API key is available when provider=openai.

        Returns:
            EmbeddingSettings: Self, after validation.

        Raises:
            ValueError: If provider is openai but key is missing.
        """
        if self.provider == EmbeddingProvider.OPENAI and not self.openai_api_key:
            raise ValueError(
                "EMBEDDING_OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai."
            )
        return self


class LLMSettings(BaseSettings):
    """LLM provider, model selection, and generation parameters.

    Defaults to Anthropic claude-sonnet-4-6 — best balance of capability
    and cost for RAG answer generation as of mid-2025.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    provider: LLMProvider = Field(
        default=LLMProvider.ANTHROPIC,
        description="LLM provider: 'openai', 'anthropic', or 'ollama'",
    )
    model: str = Field(
        default="claude-sonnet-4-6",
        description="Model identifier (e.g. 'gpt-4o', 'claude-sonnet-4-6')",
    )
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = Field(
        default=0.1,
        description="Sampling temperature. Low values (0.0–0.2) reduce hallucination risk.",
    )
    max_tokens: int = Field(
        default=2048, ge=64, le=16384, description="Maximum tokens to generate per response"
    )
    openai_api_key: str | None = Field(default=None, description="OpenAI API key")
    anthropic_api_key: str | None = Field(default=None, description="Anthropic API key")
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server base URL (only used when provider=ollama)",
    )

    @model_validator(mode="after")
    def check_required_api_key(self) -> "LLMSettings":
        """Ensure the API key matching the selected provider is present.

        Returns:
            LLMSettings: Self, after validation.

        Raises:
            ValueError: If the required API key is absent.
        """
        if self.provider == LLMProvider.OPENAI and not self.openai_api_key:
            raise ValueError("LLM_OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        if self.provider == LLMProvider.ANTHROPIC and not self.anthropic_api_key:
            raise ValueError("LLM_ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic.")
        return self


class RetrievalSettings(BaseSettings):
    """Retrieval pipeline: top-k values, RRF, chunking, and reranking config."""

    model_config = SettingsConfigDict(
        env_prefix="RETRIEVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    top_k_dense: int = Field(default=20, ge=1, le=500, description="Candidate count from dense retrieval")
    top_k_sparse: int = Field(default=20, ge=1, le=500, description="Candidate count from BM25 retrieval")
    rerank_top_n: int = Field(default=5, ge=1, le=50, description="Final result count after reranking")
    rrf_k: int = Field(
        default=60, ge=1,
        description="RRF smoothing constant k=60 (empirically validated default)",
    )
    chunker_strategy: ChunkerStrategy = Field(
        default=ChunkerStrategy.SENTENCE_WINDOW,
        description="Chunking strategy applied during ingestion",
    )
    chunk_size: int = Field(default=512, ge=64, le=4096, description="Target chunk size in tokens")
    chunk_overlap: int = Field(default=64, ge=0, description="Token overlap between consecutive chunks")
    sentence_window_size: int = Field(
        default=3, ge=1, le=10,
        description="Number of surrounding sentences stored per chunk (SentenceWindowChunker)",
    )
    expand_adjacent_chunks: bool = Field(
        default=False,
        description="SemanticChunker only: include n=1 adjacent chunks in context expansion",
    )
    cohere_api_key: str | None = Field(
        default=None,
        description="Cohere API key. If absent, falls back to local cross-encoder reranking.",
    )
    cohere_rerank_model: str = Field(default="rerank-english-v3.0", description="Cohere rerank model")
    cross_encoder_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="HuggingFace cross-encoder model used when Cohere key is absent",
    )

    @model_validator(mode="after")
    def overlap_must_be_less_than_chunk_size(self) -> "RetrievalSettings":
        """Validate that chunk_overlap < chunk_size.

        Returns:
            RetrievalSettings: Self, after validation.

        Raises:
            ValueError: If overlap >= chunk_size.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})."
            )
        return self

    @model_validator(mode="after")
    def rerank_top_n_must_be_lte_dense_top_k(self) -> "RetrievalSettings":
        """Validate reranker has enough candidates to work with.

        Returns:
            RetrievalSettings: Self, after validation.

        Raises:
            ValueError: If rerank_top_n > top_k_dense.
        """
        if self.rerank_top_n > self.top_k_dense:
            raise ValueError(
                f"rerank_top_n ({self.rerank_top_n}) must be <= "
                f"top_k_dense ({self.top_k_dense})."
            )
        return self


class GuardrailSettings(BaseSettings):
    """Faithfulness check thresholds and NLP model selection."""

    model_config = SettingsConfigDict(
        env_prefix="GUARDRAIL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    faithfulness_threshold: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.85,
        description="Minimum faithfulness score before flagging response",
    )
    min_citation_coverage: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.70,
        description="Minimum fraction of answer sentences that must have a citation",
    )
    enable_fast_check: bool = Field(
        default=True, description="Enable regex + NER-based fast faithfulness pre-screen"
    )
    enable_llm_check: bool = Field(
        default=True, description="Enable LLM self-check when fast check flags a response"
    )
    spacy_model: str = Field(
        default="en_core_web_sm", description="spaCy pipeline name for NER"
    )


class ChromaSettings(BaseSettings):
    """ChromaDB connection and collection settings."""

    model_config = SettingsConfigDict(
        env_prefix="CHROMA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(default="localhost", description="Chroma server host")
    port: int = Field(default=8000, ge=1, le=65535, description="Chroma HTTP port")
    collection_name: str = Field(default="kb_rag_chunks", description="Chroma collection name")
    use_as_primary: bool = Field(
        default=False,
        description="Use Chroma as primary vector store instead of pgvector",
    )

    @property
    def http_url(self) -> str:
        """Chroma HTTP client URL.

        Returns:
            str: http://host:port
        """
        return f"http://{self.host}:{self.port}"


class LlamaParseSettings(BaseSettings):
    """LlamaParse cloud API settings."""

    model_config = SettingsConfigDict(
        env_prefix="LLAMA_PARSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    api_key: str | None = Field(
        default=None,
        description="LlamaParse API key. If absent, falls back to Unstructured.",
    )
    result_type: Literal["markdown", "text"] = Field(
        default="markdown", description="Output format. 'markdown' preserves tables."
    )
    num_workers: int = Field(default=4, ge=1, le=16, description="Concurrent upload workers")
    verbose: bool = Field(default=False, description="Enable LlamaParse debug output")


class APISettings(BaseSettings):
    """FastAPI server and security settings."""

    model_config = SettingsConfigDict(
        env_prefix="API_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(default="0.0.0.0", description="Bind address")
    port: int = Field(default=8080, ge=1, le=65535, description="HTTP port")
    debug: bool = Field(default=False, description="Enable FastAPI debug mode")
    reload: bool = Field(default=False, description="Enable uvicorn auto-reload (dev only)")
    workers: int = Field(default=1, ge=1, description="Uvicorn worker count")
    cors_origins: list[str] = Field(default=["*"], description="Allowed CORS origins")
    rate_limit_per_minute: int = Field(
        default=100, ge=1, description="Max requests per minute per API key"
    )
    webhook_secret: str | None = Field(
        default=None, description="HMAC-SHA256 secret for verifying incoming webhooks"
    )


class WatcherSettings(BaseSettings):
    """File system watcher settings."""

    model_config = SettingsConfigDict(
        env_prefix="WATCHER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    watch_directory: str = Field(
        default="./watched_docs", description="Directory to monitor for new/modified documents"
    )
    debounce_seconds: float = Field(
        default=2.0, ge=0.1, le=60.0,
        description="Suppress duplicate events for the same file within this window",
    )
    file_extensions: list[str] = Field(
        default=[".pdf", ".md", ".txt"],
        description="File extensions that trigger an ingest task",
    )


# ---------------------------------------------------------------------------
# Root settings object
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Root configuration object aggregating all settings groups.

    Sub-settings are exposed as properties (not nested fields) so that each
    group's env-prefix is resolved independently without stacking.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Literal["development", "production", "test"] = Field(
        default="development", description="Runtime environment tag"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", description="Minimum log level"
    )
    log_format: Literal["json", "console"] = Field(
        default="console",
        description="'json' for production log aggregators; 'console' for dev",
    )

    @property
    def database(self) -> DatabaseSettings:
        """Database connection and pool settings."""
        return DatabaseSettings()

    @property
    def redis(self) -> RedisSettings:
        """Redis connection and pool settings."""
        return RedisSettings()

    @property
    def embedding(self) -> EmbeddingSettings:
        """Embedding model and batching settings."""
        return EmbeddingSettings()

    @property
    def llm(self) -> LLMSettings:
        """LLM provider and generation settings."""
        return LLMSettings()

    @property
    def retrieval(self) -> RetrievalSettings:
        """Retrieval pipeline parameters."""
        return RetrievalSettings()

    @property
    def guardrails(self) -> GuardrailSettings:
        """Faithfulness guardrail thresholds."""
        return GuardrailSettings()

    @property
    def chroma(self) -> ChromaSettings:
        """ChromaDB settings."""
        return ChromaSettings()

    @property
    def llama_parse(self) -> LlamaParseSettings:
        """LlamaParse cloud API settings."""
        return LlamaParseSettings()

    @property
    def api(self) -> APISettings:
        """FastAPI server and security settings."""
        return APISettings()

    @property
    def watcher(self) -> WatcherSettings:
        """File watcher settings."""
        return WatcherSettings()

    @property
    def is_production(self) -> bool:
        """True when running in a production environment."""
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        """True when running in a development environment."""
        return self.environment == "development"

    @property
    def is_test(self) -> bool:
        """True when running under the test suite."""
        return self.environment == "test"


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton.

    The singleton is loaded once on first call and reused for the process
    lifetime. Call ``get_settings.cache_clear()`` in tests to force a reload.

    Returns:
        Settings: Validated application settings.
    """
    return Settings()
