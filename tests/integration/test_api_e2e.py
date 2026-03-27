"""
Integration tests — API layer end-to-end.

Spins up the FastAPI app with a TestClient and exercises real HTTP routes
against live PostgreSQL and Redis services.  LLM calls are still mocked
(avoiding API cost + flakiness) but all storage and retrieval I/O is real.

Requires: docker compose up -d
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb_rag.generation.citations import CitedResponse, Citation, SourceNode
from kb_rag.generation.guardrails import GuardrailResult
from kb_rag.storage.vector_store import SearchResult

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def api_client(apply_migrations):
    """TestClient wired to the real application with lifespan disabled."""
    from kb_rag.api.main import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_health_returns_ok_or_degraded(self, api_client: TestClient) -> None:
        resp = api_client.get("/health")
        assert resp.status_code in (200, 503)
        data = resp.json()
        assert "status" in data
        assert "components" in data

    def test_postgres_component_reported(self, api_client: TestClient) -> None:
        resp = api_client.get("/health")
        if resp.status_code == 200:
            data = resp.json()
            assert "postgres" in data["components"]

    def test_redis_component_reported(self, api_client: TestClient) -> None:
        resp = api_client.get("/health")
        if resp.status_code == 200:
            data = resp.json()
            assert "redis" in data["components"]


# ---------------------------------------------------------------------------
# /metrics endpoint
# ---------------------------------------------------------------------------


class TestMetricsEndpoint:
    def test_metrics_returns_prometheus_format(self, api_client: TestClient) -> None:
        resp = api_client.get("/metrics")
        assert resp.status_code == 200
        assert "kb_rag_" in resp.text
        assert "# HELP" in resp.text
        assert "# TYPE" in resp.text


# ---------------------------------------------------------------------------
# Sources endpoints (real DB)
# ---------------------------------------------------------------------------


class TestSourcesEndpoints:
    def test_list_sources_empty_db(
        self, api_client: TestClient, clean_tables
    ) -> None:
        resp = api_client.get("/sources")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["documents"] == []

    def test_list_sources_pagination(
        self,
        api_client: TestClient,
        clean_tables,
        vector_store,
    ) -> None:
        """After inserting 3 documents, pagination should work correctly."""
        # Use asyncio.run inside a sync test to seed DB
        import asyncio

        async def _seed() -> None:
            for i in range(3):
                await vector_store.upsert_document(
                    source_path=f"/seed/{i}.md",
                    source_url=None,
                    content_hash=f"hash-{i}-{uuid.uuid4()}",
                    metadata={"title": f"Doc {i}", "source_type": "markdown"},
                )

        asyncio.get_event_loop().run_until_complete(_seed())

        resp = api_client.get("/sources?limit=2&offset=0")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert len(data["documents"]) == 2

        resp2 = api_client.get("/sources?limit=2&offset=2")
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert len(data2["documents"]) == 1

    def test_get_unknown_document_returns_404(
        self, api_client: TestClient, clean_tables
    ) -> None:
        fake_id = str(uuid.uuid4())
        resp = api_client.get(f"/sources/{fake_id}")
        assert resp.status_code == 404

    def test_get_document_with_chunks(
        self,
        api_client: TestClient,
        clean_tables,
        vector_store,
        embedder,
    ) -> None:
        import asyncio

        doc_id_holder: list[uuid.UUID] = []

        async def _seed() -> None:
            embedding = await embedder.embed_query("Sample chunk content")
            doc_id = await vector_store.upsert_document(
                source_path="/seed/detail.md",
                source_url=None,
                content_hash=f"detail-hash-{uuid.uuid4()}",
                metadata={"title": "Detail Doc", "source_type": "markdown"},
            )
            doc_id_holder.append(doc_id)
            await vector_store.upsert_chunks(doc_id, [
                {
                    "chunk_index": 0,
                    "content": "Sample chunk content for detail test.",
                    "embedding": embedding,
                    "metadata": {"chunk_index": 0, "token_count": 7},
                }
            ])

        asyncio.get_event_loop().run_until_complete(_seed())

        resp = api_client.get(f"/sources/{doc_id_holder[0]}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["document"]["document_id"] == str(doc_id_holder[0])
        assert len(data["chunks"]) == 1
        assert data["chunks"][0]["content"] == "Sample chunk content for detail test."

    def test_delete_document(
        self,
        api_client: TestClient,
        clean_tables,
        vector_store,
        embedder,
    ) -> None:
        import asyncio

        doc_id_holder: list[uuid.UUID] = []

        async def _seed() -> None:
            emb = await embedder.embed_query("Delete me")
            doc_id = await vector_store.upsert_document(
                source_path="/seed/delete_me.md",
                source_url=None,
                content_hash=f"delete-hash-{uuid.uuid4()}",
                metadata={"source_type": "markdown"},
            )
            doc_id_holder.append(doc_id)
            await vector_store.upsert_chunks(doc_id, [{
                "chunk_index": 0,
                "content": "Delete me.",
                "embedding": emb,
                "metadata": {"chunk_index": 0},
            }])

        asyncio.get_event_loop().run_until_complete(_seed())

        resp = api_client.delete(f"/sources/{doc_id_holder[0]}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["chunks_deleted"] == 1

        # Verify it's gone
        resp2 = api_client.get(f"/sources/{doc_id_holder[0]}")
        assert resp2.status_code == 404


# ---------------------------------------------------------------------------
# Query endpoint (LLM mocked, retrieval real)
# ---------------------------------------------------------------------------


class TestQueryEndpoint:
    def test_query_with_no_data_returns_404(
        self, api_client: TestClient, clean_tables
    ) -> None:
        """With an empty DB, the query should return 404 (no candidates)."""
        import kb_rag.api.routes.query as qmod
        from kb_rag.retrieval.hybrid import RetrievalError

        with patch.object(
            qmod._pipeline,
            "_get_retriever",
            return_value=MagicMock(
                retrieve=AsyncMock(
                    side_effect=RetrievalError("empty", stage="search")
                )
            ),
        ):
            resp = api_client.post(
                "/query", json={"query": "What is BM25?"}
            )

        assert resp.status_code == 404

    def test_query_returns_answer_with_mocked_llm(
        self,
        api_client: TestClient,
        clean_tables,
        vector_store,
        bm25_store,
        embedder,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Full query pipeline with real retrieval + mocked LLM."""
        import asyncio
        import kb_rag.api.routes.query as qmod

        # Seed one chunk
        async def _seed() -> None:
            emb = await embedder.embed_query("BM25 sparse retrieval")
            doc_id = await vector_store.upsert_document(
                source_path="/seed/q.md",
                source_url=None,
                content_hash=f"q-hash-{uuid.uuid4()}",
                metadata={"title": "Query Test Doc", "source_type": "markdown"},
            )
            await vector_store.upsert_chunks(doc_id, [{
                "chunk_index": 0,
                "content": "BM25 is a sparse keyword-based retrieval algorithm.",
                "embedding": emb,
                "metadata": {
                    "chunk_index": 0,
                    "title": "Query Test Doc",
                    "source_path": "/seed/q.md",
                    "original_content": "BM25 is a sparse keyword-based retrieval algorithm.",
                },
            }])
            await bm25_store.rebuild_from_db(session_factory)

        asyncio.get_event_loop().run_until_complete(_seed())

        answer_text = "BM25 is a sparse keyword-based retrieval algorithm [SOURCE_1]."
        sr = SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            content="BM25 is a sparse keyword-based retrieval algorithm.",
            metadata={
                "title": "Query Test Doc",
                "source_path": "/seed/q.md",
                "source_url": None,
                "page_number": None,
                "heading_path": None,
                "original_content": "BM25 is a sparse keyword-based retrieval algorithm.",
            },
            score=0.9,
            rank=1,
        )
        from kb_rag.generation.citations import CitedResponse, Citation, SourceNode
        from kb_rag.generation.guardrails import GuardrailResult

        cited = CitedResponse(
            answer=answer_text,
            citations=[Citation(
                ref_id=1, document_title="Query Test Doc",
                source_path="/seed/q.md", source_url=None,
                page_number=None, heading_path=None,
                excerpt="BM25 is a sparse keyword-based retrieval algorithm.",
                relevance_score=0.9,
            )],
            source_nodes=[SourceNode(
                ref_id=1, chunk_id=str(sr.chunk_id),
                document_id=str(sr.document_id),
                content=sr.content, original_content=sr.content,
                metadata=sr.metadata, score=sr.score,
            )],
            cited_indices={1},
            uncited_source_ids=[],
        )
        gr = GuardrailResult(passed=True, faithfulness_score=1.0)

        with (
            patch.object(
                qmod._pipeline, "_get_generator",
                return_value=MagicMock(generate=AsyncMock(return_value=answer_text)),
            ),
            patch.object(
                qmod._pipeline._citation_extractor, "extract", return_value=cited
            ),
            patch.object(
                qmod._pipeline, "_get_guardrail",
                return_value=MagicMock(
                    check=AsyncMock(return_value=(answer_text, gr))
                ),
            ),
            patch("kb_rag.api.routes.query.get_settings") as ms,
        ):
            ms.return_value.retrieval.rerank_top_n = 5
            resp = api_client.post("/query", json={"query": "What is BM25?"})

        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "query_id" in data
        assert len(data["citations"]) >= 1
