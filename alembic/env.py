"""
Alembic environment configuration for kb-rag.

Uses an async engine (asyncpg) to run migrations, keeping the driver stack
consistent with the application. A synchronous wrapper bridges Alembic's
synchronous runner with the async engine via ``connection.run_sync``.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

# Import ORM metadata so Alembic can auto-generate migrations.
# Conditional import so `alembic history` works before Phase 3 models exist.
try:
    from kb_rag.storage.models import Base as StorageBase  # noqa: F401

    target_metadata = StorageBase.metadata
except ImportError:
    from sqlalchemy import MetaData

    target_metadata = MetaData()

from kb_rag.config import get_settings  # noqa: E402

# ---------------------------------------------------------------------------
# Read alembic.ini logging config
# ---------------------------------------------------------------------------
config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Inject the database URL from pydantic settings — overrides the empty
# sqlalchemy.url in alembic.ini.
_settings = get_settings()
config.set_main_option("sqlalchemy.url", _settings.database.sync_url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode — generates SQL to stdout / file.

    Does not require a live DB connection. Useful for DBA review in production.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Execute migration steps on a synchronous connection handle.

    Passed to ``connection.run_sync`` by the async wrapper below.

    Args:
        connection: A synchronous SQLAlchemy connection provided by run_sync.
    """
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        include_schemas=False,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async engine and run migrations via run_sync.

    NullPool is used because Alembic is a one-shot process — a connection
    pool would leave idle connections open after the migration completes.
    """
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Entry point for online migration mode.

    Bridges Alembic's synchronous CLI with the async engine via asyncio.run.
    Safe because Alembic always runs in a fresh process, never inside an
    existing event loop.
    """
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
