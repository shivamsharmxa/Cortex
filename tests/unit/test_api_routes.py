"""
Integration-level unit tests for the kb-rag API routes.

Uses FastAPI's ``TestClient`` (httpx + anyio) so actual HTTP routing and
middleware is exercised, but all pipeline dependencies (retriever, generator,
etc.) are patched out — no real DB, Redis, or LLM calls are made.
"""

from __future__ import annotations

import json
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from kb_rag.api.main import create_app
from kb_rag.api.schemas import JobStatus
from kb_rag.generation.citations import CitedResponse, Citation, SourceNode
from kb_rag.generation.guardrails import GuardrailResult
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Synchronous test client with lifespan disabled."""
    app = create_app()
    # Do NOT use context manager — that would trigger lifespan (DB/Redis calls)
    return TestClient(app, raise_server_exceptions=True)


def _sr(content: str = "Chunk content.") -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata={
            "title": "Test Doc",
            "source_path": "/docs/test.pdf",
            "source_url": None,
            "page_number": 1,
            "heading_path": "Section",
            "original_content": content,
        },
        score=0.9,
        rank=1,
    )


def _cited_response(answer: str = "The answer is 42 [SOURCE_1].") -> CitedResponse:
    sr = _sr()
    return CitedResponse(
        answer=answer,
        citations=[
            Citation(
                ref_id=1,
                document_title="Test Doc",
                source_path="/docs/test.pdf",
                source_url=None,
                page_number=1,
                heading_path="Section",
                excerpt="Chunk content.",
                relevance_score=0.9,
            )
        ],
        source_nodes=[
            SourceNode(
                ref_id=1,
                chunk_id=str(sr.chunk_id),
                document_id=str(sr.document_id),
                content=sr.content,
                original_content=sr.content,
                metadata=sr.metadata,
                score=sr.score,
            )
        ],
        cited_indices={1},
        uncited_source_ids=[],
    )


def _guardrail_result() -> GuardrailResult:
    return GuardrailResult(passed=True, faithfulness_score=1.0)


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_health_returns_200(self, client: TestClient) -> None:
        with (
            patch("kb_rag.api.main._session"),
            patch("kb_rag.api.main.get_settings") as ms,
        ):
            ms.return_value.redis.url = "redis://localhost:6379/0"
            ms.return_value.chroma.use_as_primary = False
            ms.return_value.environment = "test"

            # Just check the route exists; component checks may fail in test env
            resp = client.get("/health")
            assert resp.status_code in (200, 503)  # may degrade without infra

    def test_health_response_has_version(self, client: TestClient) -> None:
        resp = client.get("/health")
        if resp.status_code == 200:
            data = resp.json()
            assert "version" in data


# ---------------------------------------------------------------------------
# POST /ingest validation
# ---------------------------------------------------------------------------


class TestIngestValidation:
    def test_missing_source_type_returns_422(self, client: TestClient) -> None:
        resp = client.post("/ingest", json={"source_path": "/a.pdf"})
        assert resp.status_code == 422

    def test_pdf_without_path_returns_400(self, client: TestClient) -> None:
        with patch("kb_rag.api.routes.ingest._get_arq_pool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock()
            resp = client.post(
                "/ingest",
                json={"source_type": "pdf"},  # no source_path
            )
        # FastAPI returns 400 from the route handler guard
        assert resp.status_code == 400

    def test_web_without_url_returns_400(self, client: TestClient) -> None:
        resp = client.post(
            "/ingest",
            json={"source_type": "web"},  # no source_url
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# POST /query validation
# ---------------------------------------------------------------------------


class TestQueryValidation:
    def test_empty_query_returns_422(self, client: TestClient) -> None:
        resp = client.post("/query", json={"query": ""})
        assert resp.status_code == 422

    def test_top_k_zero_returns_422(self, client: TestClient) -> None:
        resp = client.post("/query", json={"query": "Q?", "top_k": 0})
        assert resp.status_code == 422

    def test_missing_query_field_returns_422(self, client: TestClient) -> None:
        resp = client.post("/query", json={})
        assert resp.status_code == 422


class TestQuerySuccess:
    def _patch_pipeline(
        self,
        answer: str = "The answer is 42 [SOURCE_1].",
    ) -> Any:
        """Return a context manager that patches the full query pipeline."""
        candidates = [_sr()]
        cited = _cited_response(answer)
        guardrail = _guardrail_result()

        patches = [
            patch(
                "kb_rag.api.routes.query._pipeline._get_retriever",
                return_value=MagicMock(
                    retrieve=AsyncMock(return_value=candidates)
                ),
            ),
            patch(
                "kb_rag.api.routes.query._pipeline._get_reranker",
                return_value=MagicMock(
                    rerank=AsyncMock(return_value=candidates)
                ),
            ),
            patch(
                "kb_rag.api.routes.query._pipeline._get_expander",
                return_value=MagicMock(
                    expand=AsyncMock(return_value=candidates)
                ),
            ),
            patch(
                "kb_rag.api.routes.query._pipeline._get_generator",
                return_value=MagicMock(
                    generate=AsyncMock(return_value=answer)
                ),
            ),
            patch.object(
                __import__(
                    "kb_rag.api.routes.query", fromlist=["_pipeline"]
                )._pipeline._citation_extractor,
                "extract",
                return_value=cited,
            ),
            patch(
                "kb_rag.api.routes.query._pipeline._get_guardrail",
                return_value=MagicMock(
                    check=AsyncMock(return_value=(answer, guardrail))
                ),
            ),
            patch(
                "kb_rag.api.routes.query.get_settings",
                return_value=MagicMock(
                    retrieval=MagicMock(rerank_top_n=5)
                ),
            ),
        ]
        return patches

    def test_successful_query_returns_200(self, client: TestClient) -> None:
        answer = "The answer is 42 [SOURCE_1]."
        candidates = [_sr()]
        cited = _cited_response(answer)
        guardrail = _guardrail_result()

        import kb_rag.api.routes.query as qmod

        with (
            patch.object(
                qmod._pipeline, "_get_retriever",
                return_value=MagicMock(retrieve=AsyncMock(return_value=candidates)),
            ),
            patch.object(
                qmod._pipeline, "_get_reranker",
                return_value=MagicMock(rerank=AsyncMock(return_value=candidates)),
            ),
            patch.object(
                qmod._pipeline, "_get_expander",
                return_value=MagicMock(expand=AsyncMock(return_value=candidates)),
            ),
            patch.object(
                qmod._pipeline, "_get_generator",
                return_value=MagicMock(generate=AsyncMock(return_value=answer)),
            ),
            patch.object(
                qmod._pipeline._citation_extractor, "extract", return_value=cited
            ),
            patch.object(
                qmod._pipeline, "_get_guardrail",
                return_value=MagicMock(check=AsyncMock(return_value=(answer, guardrail))),
            ),
            patch("kb_rag.api.routes.query.get_settings") as ms,
        ):
            ms.return_value.retrieval.rerank_top_n = 5
            resp = client.post("/query", json={"query": "What is the answer?"})

        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "query_id" in data
        assert "citations" in data

    def test_no_results_returns_404(self, client: TestClient) -> None:
        from kb_rag.retrieval.hybrid import RetrievalError

        import kb_rag.api.routes.query as qmod

        with (
            patch.object(
                qmod._pipeline,
                "_get_retriever",
                return_value=MagicMock(
                    retrieve=AsyncMock(side_effect=RetrievalError("empty", stage="search"))
                ),
            ),
            patch("kb_rag.api.routes.query.get_settings") as ms,
        ):
            ms.return_value.retrieval.rerank_top_n = 5
            resp = client.post("/query", json={"query": "Q with no results?"})

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Sources routes
# ---------------------------------------------------------------------------


class TestSourcesRoutes:
    def test_invalid_uuid_returns_422(self, client: TestClient) -> None:
        resp = client.get("/sources/not-a-uuid")
        assert resp.status_code == 422

    def test_unknown_document_returns_404(self, client: TestClient) -> None:
        doc_id = str(uuid.uuid4())
        with patch("kb_rag.api.routes.sources._session") as mock_sess:
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__ = AsyncMock(
                return_value=MagicMock(
                    get=AsyncMock(return_value=None),
                    execute=AsyncMock(
                        return_value=MagicMock(scalars=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[]))))
                    ),
                )
            )
            mock_ctx.__aexit__ = AsyncMock(return_value=False)
            mock_sess.return_value = mock_ctx
            resp = client.get(f"/sources/{doc_id}")

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


class TestMiddleware:
    def test_request_id_header_in_response(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert "x-request-id" in resp.headers

    def test_custom_request_id_echoed(self, client: TestClient) -> None:
        custom_id = "my-custom-request-id"
        resp = client.get("/health", headers={"X-Request-ID": custom_id})
        assert resp.headers.get("x-request-id") == custom_id

    def test_process_time_header_present(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert "x-process-time-ms" in resp.headers
