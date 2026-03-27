"""
Unit tests for kb_rag/observability/metrics.py and logging.py.

No real Prometheus server or Redis calls — tests verify metric wiring,
the timed context manager, and the logging configurator.
"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prometheus_client import CollectorRegistry  # type: ignore[import]


# ---------------------------------------------------------------------------
# Metrics wiring
# ---------------------------------------------------------------------------


class TestMetricsObject:
    def test_metrics_singleton_importable(self) -> None:
        from kb_rag.observability.metrics import METRICS

        assert METRICS is not None

    def test_all_metric_fields_present(self) -> None:
        from kb_rag.observability.metrics import METRICS

        required = [
            "ingest_documents",
            "ingest_chunks",
            "ingest_errors",
            "ingest_duration",
            "queries",
            "query_duration",
            "retrieval_duration",
            "rerank_duration",
            "generation_duration",
            "guardrail_duration",
            "faithfulness_score",
            "guardrail_triggered",
            "guardrail_failed",
            "embedding_cache_hits",
            "embedding_cache_misses",
            "document_count",
            "chunk_count",
        ]
        for attr in required:
            assert hasattr(METRICS, attr), f"METRICS missing attribute '{attr}'"

    def test_counters_can_be_incremented(self) -> None:
        from kb_rag.observability.metrics import _build_metrics

        # Build a fresh isolated registry so test metrics don't pollute the module-level one
        reg = CollectorRegistry(auto_describe=True)
        m = _build_metrics(reg)
        m.ingest_documents.inc()
        m.ingest_chunks.inc(5)
        # No assertion needed — absence of exception is the contract

    def test_labelled_counter_accepts_stage(self) -> None:
        from kb_rag.observability.metrics import _build_metrics

        reg = CollectorRegistry(auto_describe=True)
        m = _build_metrics(reg)
        m.ingest_errors.labels(stage="load").inc()
        m.ingest_errors.labels(stage="embed").inc()

    def test_histogram_can_observe(self) -> None:
        from kb_rag.observability.metrics import _build_metrics

        reg = CollectorRegistry(auto_describe=True)
        m = _build_metrics(reg)
        m.query_duration.observe(0.123)
        m.faithfulness_score.observe(0.95)

    def test_gauge_can_be_set(self) -> None:
        from kb_rag.observability.metrics import _build_metrics

        reg = CollectorRegistry(auto_describe=True)
        m = _build_metrics(reg)
        m.document_count.set(42)
        m.chunk_count.set(1000)


# ---------------------------------------------------------------------------
# timed context manager
# ---------------------------------------------------------------------------


class TestTimed:
    def test_records_elapsed_time(self) -> None:
        from kb_rag.observability.metrics import _build_metrics, timed

        reg = CollectorRegistry(auto_describe=True)
        m = _build_metrics(reg)

        observed: list[float] = []
        m.query_duration.observe = lambda v: observed.append(v)  # type: ignore[method-assign]

        with timed(m.query_duration):
            time.sleep(0.01)

        assert len(observed) == 1
        assert observed[0] >= 0.01

    def test_records_even_on_exception(self) -> None:
        from kb_rag.observability.metrics import _build_metrics, timed

        reg = CollectorRegistry(auto_describe=True)
        m = _build_metrics(reg)

        observed: list[float] = []
        m.query_duration.observe = lambda v: observed.append(v)  # type: ignore[method-assign]

        with pytest.raises(ValueError):
            with timed(m.query_duration):
                raise ValueError("oops")

        # Observation must still happen despite the exception
        assert len(observed) == 1


# ---------------------------------------------------------------------------
# /metrics HTTP endpoint
# ---------------------------------------------------------------------------


class TestMetricsEndpoint:
    def test_metrics_router_importable(self) -> None:
        from kb_rag.observability.metrics import metrics_router

        assert metrics_router is not None

    def test_metrics_endpoint_registered(self) -> None:
        from kb_rag.observability.metrics import metrics_router

        paths = [route.path for route in metrics_router.routes]  # type: ignore[attr-defined]
        assert "/metrics" in paths

    def test_metrics_response_contains_kb_rag_prefix(self) -> None:
        from fastapi.testclient import TestClient
        from fastapi import FastAPI
        from kb_rag.observability.metrics import metrics_router

        app = FastAPI()
        app.include_router(metrics_router)
        client = TestClient(app)

        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "kb_rag_" in resp.text


# ---------------------------------------------------------------------------
# refresh_size_gauges
# ---------------------------------------------------------------------------


class TestRefreshSizeGauges:
    @pytest.mark.asyncio
    async def test_updates_gauges_on_success(self) -> None:
        from kb_rag.observability.metrics import refresh_size_gauges, METRICS

        recorded: dict[str, int] = {}
        METRICS.document_count.set = lambda v: recorded.__setitem__("docs", v)  # type: ignore[method-assign]
        METRICS.chunk_count.set = lambda v: recorded.__setitem__("chunks", v)  # type: ignore[method-assign]

        mock_result = MagicMock(scalar_one=MagicMock(return_value=10))
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("kb_rag.observability.metrics._session", return_value=mock_session):
            await refresh_size_gauges()

        assert recorded.get("docs") == 10
        assert recorded.get("chunks") == 10

    @pytest.mark.asyncio
    async def test_db_failure_does_not_raise(self) -> None:
        from kb_rag.observability.metrics import refresh_size_gauges

        with patch(
            "kb_rag.observability.metrics._session",
            side_effect=RuntimeError("DB down"),
        ):
            await refresh_size_gauges()  # Must not raise


# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------


class TestConfigureLogging:
    def test_console_format_does_not_raise(self) -> None:
        from kb_rag.observability.logging import configure_logging

        configure_logging(log_format="console", log_level="INFO")

    def test_json_format_does_not_raise(self) -> None:
        from kb_rag.observability.logging import configure_logging

        configure_logging(log_format="json", log_level="WARNING")

    def test_debug_level_does_not_raise(self) -> None:
        from kb_rag.observability.logging import configure_logging

        configure_logging(log_format="console", log_level="DEBUG")

    def test_idempotent_second_call(self) -> None:
        from kb_rag.observability.logging import configure_logging

        configure_logging(log_format="console", log_level="INFO")
        configure_logging(log_format="json", log_level="ERROR")
        # Should not raise on second call
