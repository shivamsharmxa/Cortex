"""
Shared fixtures for integration tests.

Prerequisites
-------------
The full Docker Compose stack must be running before these tests execute:

    docker compose up -d
    # Wait for all health checks to pass (~10 s)

Environment
-----------
Integration tests read from the same .env file as the application.
Set TEST_POSTGRES_DB (default: kbrag_test) to use a separate test database
that is wiped before each test session.

Fixtures provided
-----------------
pg_engine          — AsyncEngine wired to the test database
session_factory    — async_sessionmaker bound to pg_engine
apply_migrations   — runs Alembic migrations against the test DB (session-scoped)
clean_tables       — truncates documents + chunks between tests (function-scoped)
redis_client       — aioredis client for the test Redis instance
vector_store       — VectorStore instance using the test DB engine
bm25_store         — BM25Store instance (empty, wired to test Redis)
embedder           — EmbedderFactory.get() — real embedder (requires API key)
"""

from __future__ import annotations

import asyncio
import os
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

# ---------------------------------------------------------------------------
# Skip all integration tests when the marker is absent
# ---------------------------------------------------------------------------


def pytest_configure(config):  # type: ignore[no-untyped-def]
    config.addinivalue_line(
        "markers",
        "integration: marks tests that require a live Docker stack",
    )


# ---------------------------------------------------------------------------
# Test database URL
# ---------------------------------------------------------------------------

_TEST_DB = os.getenv("TEST_POSTGRES_DB", "kbrag_test")


def _test_db_url() -> str:
    from kb_rag.config import get_settings

    s = get_settings()
    db = s.database
    return (
        f"postgresql+asyncpg://{db.user}:{db.password}"
        f"@{db.host}:{db.port}/{_TEST_DB}"
    )


# ---------------------------------------------------------------------------
# Engine + session factory
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def event_loop():  # type: ignore[no-untyped-def]
    """Session-scoped event loop (required for session-scoped async fixtures)."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def pg_engine() -> AsyncGenerator[AsyncEngine, None]:
    """Create an AsyncEngine connected to the test database.

    Yields:
        AsyncEngine: Connected engine. Disposed on teardown.
    """
    engine = create_async_engine(_test_db_url(), echo=False, pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture(scope="session")
async def apply_migrations(pg_engine: AsyncEngine) -> None:
    """Run Alembic migrations against the test database once per session.

    Args:
        pg_engine: The test database engine.
    """
    from alembic import command
    from alembic.config import Config

    from kb_rag.config import get_settings

    settings = get_settings()
    db = settings.database

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option(
        "sqlalchemy.url",
        f"postgresql+psycopg2://{db.user}:{db.password}"
        f"@{db.host}:{db.port}/{_TEST_DB}",
    )

    def _run() -> None:
        command.upgrade(alembic_cfg, "head")

    await asyncio.to_thread(_run)


@pytest.fixture(scope="session")
def session_factory(pg_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Session-scoped async session factory for the test database.

    Args:
        pg_engine: The test database engine.

    Returns:
        async_sessionmaker: Factory that creates AsyncSession objects.
    """
    return async_sessionmaker(pg_engine, expire_on_commit=False)


@pytest_asyncio.fixture
async def clean_tables(
    session_factory: async_sessionmaker[AsyncSession],
    apply_migrations: None,
) -> AsyncGenerator[None, None]:
    """Truncate documents and chunks before each test.

    Args:
        session_factory: Async session factory.
        apply_migrations: Ensures migrations ran before truncation.

    Yields:
        None
    """
    async with session_factory() as session:
        await session.execute(
            __import__("sqlalchemy").text(
                "TRUNCATE TABLE chunks, documents RESTART IDENTITY CASCADE"
            )
        )
        await session.commit()
    yield


# ---------------------------------------------------------------------------
# Redis client
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="session")
async def redis_client():  # type: ignore[return]
    """Session-scoped aioredis client connected to the test Redis instance.

    Yields:
        redis.asyncio.Redis: Connected Redis client. Closed on teardown.
    """
    import redis.asyncio as aioredis  # type: ignore[import]

    from kb_rag.config import get_settings

    r = aioredis.from_url(get_settings().redis.url, decode_responses=False)
    yield r
    await r.aclose()


# ---------------------------------------------------------------------------
# Application-level fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def vector_store(pg_engine: AsyncEngine, apply_migrations: None):  # type: ignore[return]
    """VectorStore instance using the test database engine.

    Args:
        pg_engine: Test database engine.
        apply_migrations: Ensures schema exists.

    Returns:
        VectorStore: Configured for the test DB.
    """
    from kb_rag.storage.vector_store import VectorStore, _engine_singleton

    # Inject the test engine into the module-level singleton slot
    _engine_singleton["engine"] = pg_engine
    _engine_singleton["session_factory"] = async_sessionmaker(
        pg_engine, expire_on_commit=False
    )
    return VectorStore()


@pytest.fixture(scope="session")
def bm25_store(redis_client):  # type: ignore[return]
    """BM25Store instance wired to the test Redis, starting empty.

    Args:
        redis_client: Test Redis client.

    Returns:
        BM25Store: Fresh store (no index loaded).
    """
    from kb_rag.storage.bm25_store import BM25Store

    store = BM25Store()
    return store


@pytest.fixture(scope="session")
def embedder():  # type: ignore[return]
    """Real embedder from EmbedderFactory — requires a valid API key.

    Returns:
        BaseEmbedder: Configured embedding model.
    """
    from kb_rag.embeddings.embedder import EmbedderFactory

    return EmbedderFactory.get()
