"""
File system watcher for automatic document ingestion.

Monitors a configurable directory for new and modified documents. When a
relevant file is detected, an ARQ ingest task is enqueued via Redis so the
ingestion pipeline runs asynchronously without blocking the watcher process.

Design decisions
----------------
Debouncing
    File editors (VS Code, Word, vim) emit multiple rapid events per save.
    We debounce by ignoring repeated events for the same path within a
    configurable window (default 2 seconds). The debounce state is kept in
    a per-path dict of last-seen timestamps.

Async task enqueueing
    ARQ is an async task queue. The watchdog event handler runs in a separate
    OS thread (watchdog's observer thread), so we bridge to the asyncio event
    loop via ``loop.call_soon_threadsafe`` → ``asyncio.ensure_future``.

Graceful shutdown
    ``FileWatcher.stop()`` signals the observer thread and waits for it to
    join before returning, ensuring no events are dropped on shutdown.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import structlog
from watchdog.events import FileCreatedEvent, FileModifiedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from kb_rag.config import get_settings

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class WatcherError(Exception):
    """Raised when the file watcher cannot be started or encounters a fatal error."""


# ---------------------------------------------------------------------------
# Event handler
# ---------------------------------------------------------------------------


class _IngestionEventHandler(FileSystemEventHandler):
    """Watchdog event handler that enqueues ingest tasks for relevant files.

    Args:
        loop: The asyncio event loop running in the main thread.
        redis_url: Redis connection URL for ARQ task enqueueing.
        watched_extensions: File suffixes (lower-case, with dot) to react to.
        debounce_seconds: Minimum seconds between events for the same file.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        redis_url: str,
        watched_extensions: list[str],
        debounce_seconds: float,
    ) -> None:
        super().__init__()
        self._loop = loop
        self._redis_url = redis_url
        self._watched_extensions = {ext.lower() for ext in watched_extensions}
        self._debounce_seconds = debounce_seconds
        # Maps file path → last event timestamp (epoch seconds)
        self._last_seen: dict[str, float] = {}

    def on_created(self, event: Any) -> None:
        """Handle file creation events.

        Args:
            event: Watchdog event object.
        """
        if isinstance(event, FileCreatedEvent) and not event.is_directory:
            self._handle_event(event.src_path, "created")

    def on_modified(self, event: Any) -> None:
        """Handle file modification events.

        Args:
            event: Watchdog event object.
        """
        if isinstance(event, FileModifiedEvent) and not event.is_directory:
            self._handle_event(event.src_path, "modified")

    def _handle_event(self, src_path: str, event_type: str) -> None:
        """Filter, debounce, and enqueue an ingest task for the given path.

        Args:
            src_path: Absolute path of the changed file.
            event_type: 'created' or 'modified'.
        """
        path = Path(src_path)

        # Only react to configured file extensions
        if path.suffix.lower() not in self._watched_extensions:
            return

        # Debounce: skip if we saw this file very recently
        now = time.monotonic()
        last = self._last_seen.get(src_path, 0.0)
        if now - last < self._debounce_seconds:
            logger.debug(
                "watcher_event_debounced",
                path=src_path,
                event_type=event_type,
                debounce_seconds=self._debounce_seconds,
            )
            return

        self._last_seen[src_path] = now

        logger.info("watcher_event_detected", path=src_path, event_type=event_type)

        # Bridge: schedule the coroutine on the main event loop from this
        # watchdog thread. asyncio is not thread-safe; call_soon_threadsafe is.
        self._loop.call_soon_threadsafe(
            asyncio.ensure_future,
            self._enqueue_ingest_task(src_path, event_type),
        )

    async def _enqueue_ingest_task(self, src_path: str, event_type: str) -> None:
        """Enqueue an ARQ ingest_document task via Redis.

        Args:
            src_path: Path of the file to ingest.
            event_type: 'created' or 'modified' (logged only, not passed to task).
        """
        try:
            import arq  # type: ignore[import]

            settings = get_settings()
            redis_settings = arq.connections.RedisSettings(
                **settings.redis.arq_settings  # type: ignore[arg-type]
            )
            async with arq.create_pool(redis_settings) as pool:
                job = await pool.enqueue_job(
                    "ingest_document",
                    path_or_url=src_path,
                    source_type=_infer_source_type(src_path),
                    metadata_overrides={},
                )
                task_id = job.job_id if job else "unknown"

            logger.info(
                "watcher_task_enqueued",
                path=src_path,
                event_type=event_type,
                task_id=task_id,
            )
        except Exception as exc:
            logger.error(
                "watcher_task_enqueue_failed",
                path=src_path,
                event_type=event_type,
                error=str(exc),
            )


# ---------------------------------------------------------------------------
# FileWatcher
# ---------------------------------------------------------------------------


class FileWatcher:
    """Manages the watchdog Observer lifecycle.

    Usage
    -----
        watcher = FileWatcher()
        await watcher.start()        # non-blocking; observer runs in background
        ...
        await watcher.stop()         # graceful shutdown
    """

    def __init__(self) -> None:
        self._observer: Observer | None = None
        self._handler: _IngestionEventHandler | None = None

    async def start(self) -> None:
        """Start the file system observer in a background thread.

        Raises:
            WatcherError: If the watch directory does not exist.
        """
        settings = get_settings()
        watch_dir = Path(settings.watcher.watch_directory).resolve()

        if not watch_dir.exists():
            watch_dir.mkdir(parents=True, exist_ok=True)
            logger.info("watcher_directory_created", path=str(watch_dir))

        loop = asyncio.get_event_loop()
        self._handler = _IngestionEventHandler(
            loop=loop,
            redis_url=settings.redis.url,
            watched_extensions=settings.watcher.file_extensions,
            debounce_seconds=settings.watcher.debounce_seconds,
        )

        self._observer = Observer()
        self._observer.schedule(self._handler, str(watch_dir), recursive=True)
        self._observer.start()

        logger.info(
            "watcher_started",
            directory=str(watch_dir),
            extensions=settings.watcher.file_extensions,
            debounce_seconds=settings.watcher.debounce_seconds,
        )

    async def stop(self) -> None:
        """Stop the observer thread and wait for it to finish.

        Safe to call even if the watcher was never started.
        """
        if self._observer is not None and self._observer.is_alive():
            self._observer.stop()
            await asyncio.to_thread(self._observer.join)
            logger.info("watcher_stopped")
        self._observer = None


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _infer_source_type(path: str) -> str:
    """Infer the loader source type from a file extension.

    Args:
        path: File path string.

    Returns:
        str: One of 'pdf', 'markdown', 'text'.
    """
    suffix = Path(path).suffix.lower()
    return {"pdf": "pdf", ".pdf": "pdf", ".md": "markdown", ".txt": "text"}.get(
        suffix, "text"
    )
