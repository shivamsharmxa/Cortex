"""
Unit tests for kb_rag/ingestion/watcher.py.

The watchdog Observer and ARQ are mocked so tests run without a running
Redis instance or real file system events.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.ingestion.watcher import FileWatcher, _infer_source_type, _IngestionEventHandler


# =============================================================================
# _infer_source_type
# =============================================================================


class TestInferSourceType:
    def test_pdf_extension(self) -> None:
        assert _infer_source_type("/docs/report.pdf") == "pdf"

    def test_markdown_extension(self) -> None:
        assert _infer_source_type("/docs/notes.md") == "markdown"

    def test_txt_extension(self) -> None:
        assert _infer_source_type("/docs/readme.txt") == "text"

    def test_unknown_extension_returns_text(self) -> None:
        assert _infer_source_type("/docs/file.xyz") == "text"


# =============================================================================
# _IngestionEventHandler debounce
# =============================================================================


class TestIngestionEventHandlerDebounce:
    """Test the debounce logic without real watchdog events."""

    def _make_handler(
        self, debounce_seconds: float = 2.0
    ) -> _IngestionEventHandler:
        loop = asyncio.new_event_loop()
        return _IngestionEventHandler(
            loop=loop,
            redis_url="redis://localhost:6379/0",
            watched_extensions=[".pdf", ".md", ".txt"],
            debounce_seconds=debounce_seconds,
        )

    def test_first_event_not_debounced(self) -> None:
        handler = self._make_handler()
        with patch.object(handler._loop, "call_soon_threadsafe") as mock_schedule:
            handler._handle_event("/tmp/test.pdf", "created")
            mock_schedule.assert_called_once()

    def test_rapid_second_event_is_debounced(self) -> None:
        handler = self._make_handler(debounce_seconds=10.0)
        with patch.object(handler._loop, "call_soon_threadsafe") as mock_schedule:
            handler._handle_event("/tmp/test.pdf", "created")
            handler._handle_event("/tmp/test.pdf", "modified")
            # Only the first event should pass through
            assert mock_schedule.call_count == 1

    def test_event_after_debounce_window_passes(self) -> None:
        handler = self._make_handler(debounce_seconds=0.01)
        with patch.object(handler._loop, "call_soon_threadsafe") as mock_schedule:
            handler._handle_event("/tmp/test.pdf", "created")
            time.sleep(0.05)  # Wait past the debounce window
            handler._handle_event("/tmp/test.pdf", "modified")
            assert mock_schedule.call_count == 2

    def test_different_files_not_debounced_together(self) -> None:
        handler = self._make_handler(debounce_seconds=10.0)
        with patch.object(handler._loop, "call_soon_threadsafe") as mock_schedule:
            handler._handle_event("/tmp/file_a.pdf", "created")
            handler._handle_event("/tmp/file_b.pdf", "created")
            assert mock_schedule.call_count == 2

    def test_ignored_extension_not_scheduled(self) -> None:
        handler = self._make_handler()
        with patch.object(handler._loop, "call_soon_threadsafe") as mock_schedule:
            handler._handle_event("/tmp/image.png", "created")
            mock_schedule.assert_not_called()


# =============================================================================
# FileWatcher lifecycle
# =============================================================================


class TestFileWatcher:
    """Tests for FileWatcher start/stop lifecycle."""

    @pytest.mark.asyncio
    async def test_start_creates_watch_directory(self, tmp_path: Path) -> None:
        watch_dir = tmp_path / "watched_docs"
        assert not watch_dir.exists()

        with (
            patch("kb_rag.ingestion.watcher.get_settings") as mock_settings,
            patch("kb_rag.ingestion.watcher.Observer") as mock_observer_cls,
        ):
            mock_settings.return_value.watcher.watch_directory = str(watch_dir)
            mock_settings.return_value.watcher.file_extensions = [".pdf", ".md"]
            mock_settings.return_value.watcher.debounce_seconds = 2.0
            mock_settings.return_value.redis.url = "redis://localhost:6379/0"
            mock_settings.return_value.redis.arq_settings = {}

            mock_observer = MagicMock()
            mock_observer.is_alive.return_value = True
            mock_observer_cls.return_value = mock_observer

            watcher = FileWatcher()
            await watcher.start()

            assert watch_dir.exists()
            mock_observer.start.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_joins_observer(self, tmp_path: Path) -> None:
        with (
            patch("kb_rag.ingestion.watcher.get_settings") as mock_settings,
            patch("kb_rag.ingestion.watcher.Observer") as mock_observer_cls,
        ):
            mock_settings.return_value.watcher.watch_directory = str(tmp_path / "w")
            mock_settings.return_value.watcher.file_extensions = [".pdf"]
            mock_settings.return_value.watcher.debounce_seconds = 2.0
            mock_settings.return_value.redis.url = "redis://localhost:6379/0"
            mock_settings.return_value.redis.arq_settings = {}

            mock_observer = MagicMock()
            mock_observer.is_alive.return_value = True
            mock_observer.join = MagicMock()
            mock_observer_cls.return_value = mock_observer

            watcher = FileWatcher()
            await watcher.start()
            await watcher.stop()

            mock_observer.stop.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_is_safe_before_start(self) -> None:
        """stop() must not raise if the watcher was never started."""
        watcher = FileWatcher()
        await watcher.stop()  # Should not raise
