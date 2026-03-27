"""
Query routes — RAG answer generation (REST and WebSocket streaming).

Endpoints
---------
POST /query
    Synchronous RAG query.  Runs the full pipeline (retrieve → rerank →
    expand → generate → guardrail → cite) and returns a ``QueryResponse``.

WebSocket /query/ws
    Streaming RAG query.  The client sends a JSON ``QueryRequest`` and
    receives newline-delimited token strings.  The final frame is a JSON
    sentinel ``{"type": "done", "query_id": "...", "citations": [...],
    "guardrail": {...}}``.

Pipeline
--------
    HybridRetriever  →  BaseReranker  →  ContextWindowExpander
    →  RAGGenerator (stream/complete)  →  CitationExtractor
    →  FaithfulnessGuard  →  Response
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import StreamingResponse

from kb_rag.api.schemas import (
    CitationOut,
    GuardrailResultOut,
    QueryRequest,
    QueryResponse,
    SourceNodeOut,
)
from kb_rag.config import get_settings
from kb_rag.embeddings.embedder import EmbedderFactory
from kb_rag.generation.citations import CitationExtractor
from kb_rag.generation.generator import RAGGenerator
from kb_rag.generation.guardrails import FaithfulnessGuard
from kb_rag.retrieval.context_window import ContextWindowExpander
from kb_rag.retrieval.hybrid import HybridRetriever, RetrievalError
from kb_rag.retrieval.reranker import RerankerFactory
from kb_rag.storage.bm25_store import BM25Store
from kb_rag.storage.vector_store import VectorStore

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


# ---------------------------------------------------------------------------
# Dependency: full query pipeline
# ---------------------------------------------------------------------------


class _QueryPipeline:
    """Lazy-initialised singleton wrapping the full RAG query pipeline.

    Constructed once at module level; heavy objects (embedder, reranker) are
    loaded on first use so startup remains fast.
    """

    def __init__(self) -> None:
        self._embedder: Any = None
        self._vector_store: VectorStore | None = None
        self._bm25_store: BM25Store | None = None
        self._retriever: HybridRetriever | None = None
        self._reranker: Any = None
        self._expander: ContextWindowExpander | None = None
        self._generator: RAGGenerator | None = None
        self._citation_extractor = CitationExtractor()
        self._guardrail: FaithfulnessGuard | None = None

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = EmbedderFactory.get()
        return self._embedder

    def _get_vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    def _get_bm25_store(self) -> BM25Store:
        if self._bm25_store is None:
            self._bm25_store = BM25Store()
        return self._bm25_store

    def _get_retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(
                embedder=self._get_embedder(),
                vector_store=self._get_vector_store(),
                bm25_store=self._get_bm25_store(),
            )
        return self._retriever

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            self._reranker = RerankerFactory.get()
        return self._reranker

    def _get_expander(self) -> ContextWindowExpander:
        if self._expander is None:
            self._expander = ContextWindowExpander(
                vector_store=self._get_vector_store()
            )
        return self._expander

    def _get_generator(self) -> RAGGenerator:
        if self._generator is None:
            self._generator = RAGGenerator()
        return self._generator

    def _get_guardrail(self) -> FaithfulnessGuard:
        if self._guardrail is None:
            self._guardrail = FaithfulnessGuard()
        return self._guardrail


_pipeline = _QueryPipeline()


# ---------------------------------------------------------------------------
# Internal pipeline runner
# ---------------------------------------------------------------------------


async def _run_pipeline(
    body: QueryRequest,
    query_id: str,
) -> tuple[QueryResponse, dict[str, float]]:
    """Execute the full RAG pipeline and return a QueryResponse.

    Args:
        body: Validated query request.
        query_id: Unique ID for this query (for logging / response).

    Returns:
        tuple: (QueryResponse, per-stage timings dict)

    Raises:
        HTTPException 404: When no relevant documents are found.
        HTTPException 500: On unrecoverable pipeline errors.
    """
    settings = get_settings()
    timings: dict[str, float] = {}

    # ── Retrieve ──────────────────────────────────────────────────────────
    t = time.perf_counter()
    try:
        candidates = await _pipeline._get_retriever().retrieve(
            query=body.query,
            filters=body.filters,
        )
    except RetrievalError as exc:
        logger.warning("retrieval_failed", query_id=query_id, stage=exc.stage, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No relevant documents found for the given query.",
        ) from exc
    timings["retrieve_ms"] = round((time.perf_counter() - t) * 1000, 2)

    if not candidates:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No relevant documents found for the given query.",
        )

    # ── Rerank ────────────────────────────────────────────────────────────
    t = time.perf_counter()
    top_n = body.top_k or settings.retrieval.rerank_top_n
    reranked = await _pipeline._get_reranker().rerank(body.query, candidates, top_n=top_n)
    timings["rerank_ms"] = round((time.perf_counter() - t) * 1000, 2)

    # ── Context expansion ─────────────────────────────────────────────────
    t = time.perf_counter()
    expanded = await _pipeline._get_expander().expand(reranked)
    timings["expand_ms"] = round((time.perf_counter() - t) * 1000, 2)

    # ── Generate ──────────────────────────────────────────────────────────
    t = time.perf_counter()
    try:
        raw_answer: str = await _pipeline._get_generator().generate(
            query=body.query,
            context_nodes=expanded,
            stream=False,
        )  # type: ignore[assignment]
    except Exception as exc:  # noqa: BLE001
        logger.error("generation_failed", query_id=query_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Answer generation failed. Please try again.",
        ) from exc
    timings["generate_ms"] = round((time.perf_counter() - t) * 1000, 2)

    # ── Citations ─────────────────────────────────────────────────────────
    cited_response = _pipeline._citation_extractor.extract(raw_answer, expanded)

    # ── Guardrails ────────────────────────────────────────────────────────
    guardrail_out: GuardrailResultOut | None = None
    final_answer = cited_response.answer

    if body.run_guardrails:
        t = time.perf_counter()
        final_answer, gr = await _pipeline._get_guardrail().check(
            answer=cited_response.answer,
            context_nodes=expanded,
        )
        timings["guardrail_ms"] = round((time.perf_counter() - t) * 1000, 2)
        guardrail_out = GuardrailResultOut(
            passed=gr.passed,
            faithfulness_score=gr.faithfulness_score,
            triggered=gr.triggered,
            fast_check_triggered=gr.fast_check_triggered,
            llm_check_triggered=gr.llm_check_triggered,
            disclaimer_prepended=gr.disclaimer_prepended,
            unsupported_claims=gr.unsupported_claims,
        )

    # ── Assemble response ─────────────────────────────────────────────────
    citations_out = [
        CitationOut(
            ref_id=c.ref_id,
            document_title=c.document_title,
            source_path=c.source_path,
            source_url=c.source_url,
            page_number=c.page_number,
            heading_path=c.heading_path,
            excerpt=c.excerpt,
            relevance_score=c.relevance_score,
        )
        for c in cited_response.citations
    ]

    source_nodes_out = [
        SourceNodeOut(
            ref_id=sn.ref_id,
            chunk_id=sn.chunk_id,
            document_id=sn.document_id,
            content=sn.content,
            original_content=sn.original_content,
            score=sn.score,
            metadata=sn.metadata,
        )
        for sn in cited_response.source_nodes
    ]

    response = QueryResponse(
        query_id=query_id,
        answer=final_answer,
        citations=citations_out,
        source_nodes=source_nodes_out,
        uncited_source_ids=cited_response.uncited_source_ids,
        guardrail=guardrail_out,
        latency_ms=timings,
    )
    return response, timings


# ---------------------------------------------------------------------------
# POST /query  (synchronous)
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=QueryResponse,
    summary="RAG query (synchronous)",
    description=(
        "Submit a natural language question. The full pipeline runs "
        "synchronously and returns a complete answer with citations."
    ),
)
async def query(body: QueryRequest, request: Request) -> QueryResponse:
    """Run the RAG pipeline and return a complete answer.

    Args:
        body: Validated query request.
        request: Starlette request (for request_id extraction).

    Returns:
        QueryResponse: Answer, citations, source nodes, guardrail result.
    """
    query_id = str(uuid.uuid4())
    request_id = getattr(request.state, "request_id", None)

    logger.info(
        "query_received",
        query_id=query_id,
        request_id=request_id,
        query_preview=body.query[:80],
        filters=body.filters,
    )

    response, timings = await _run_pipeline(body, query_id)

    logger.info(
        "query_complete",
        query_id=query_id,
        answer_length=len(response.answer),
        citations=len(response.citations),
        **timings,
    )
    return response


# ---------------------------------------------------------------------------
# POST /query/stream  (Server-Sent Events)
# ---------------------------------------------------------------------------


@router.post(
    "/stream",
    summary="RAG query (Server-Sent Events streaming)",
    description=(
        "Submit a query and receive the answer as a stream of Server-Sent "
        "Events.  Each event carries a ``data:`` payload that is either a "
        "raw token string or a terminal JSON object ``{type: done, ...}``."
    ),
    response_class=StreamingResponse,
)
async def query_stream(body: QueryRequest, request: Request) -> StreamingResponse:
    """Stream the RAG answer as Server-Sent Events.

    Args:
        body: Validated query request.
        request: Starlette request.

    Returns:
        StreamingResponse: SSE stream with token deltas and a final done event.
    """
    query_id = str(uuid.uuid4())
    request_id = getattr(request.state, "request_id", None)

    logger.info(
        "stream_query_received",
        query_id=query_id,
        request_id=request_id,
        query_preview=body.query[:80],
    )

    async def _sse_generator():  # type: ignore[return]
        timings: dict[str, float] = {}
        settings = get_settings()

        # ── Retrieve ────────────────────────────────────────────────────
        t = time.perf_counter()
        try:
            candidates = await _pipeline._get_retriever().retrieve(
                query=body.query, filters=body.filters
            )
        except RetrievalError:
            yield "data: {\"error\": \"No relevant documents found.\"}\n\n"
            return
        timings["retrieve_ms"] = round((time.perf_counter() - t) * 1000, 2)

        if not candidates:
            yield "data: {\"error\": \"No relevant documents found.\"}\n\n"
            return

        # ── Rerank + expand ─────────────────────────────────────────────
        top_n = body.top_k or settings.retrieval.rerank_top_n
        reranked = await _pipeline._get_reranker().rerank(body.query, candidates, top_n=top_n)
        expanded = await _pipeline._get_expander().expand(reranked)

        # ── Stream tokens ───────────────────────────────────────────────
        collected_tokens: list[str] = []
        t = time.perf_counter()
        try:
            token_stream = await _pipeline._get_generator().generate(
                query=body.query, context_nodes=expanded, stream=True
            )
            async for token in token_stream:  # type: ignore[union-attr]
                collected_tokens.append(token)
                yield f"data: {json.dumps(token)}\n\n"
        except Exception:  # noqa: BLE001
            yield "data: {\"error\": \"Generation failed.\"}\n\n"
            return
        timings["generate_ms"] = round((time.perf_counter() - t) * 1000, 2)

        # ── Citations + guardrails on accumulated answer ─────────────────
        full_answer = "".join(collected_tokens)
        cited = _pipeline._citation_extractor.extract(full_answer, expanded)

        guardrail_payload: dict | None = None
        if body.run_guardrails:
            _, gr = await _pipeline._get_guardrail().check(
                answer=cited.answer, context_nodes=expanded
            )
            guardrail_payload = {
                "passed": gr.passed,
                "faithfulness_score": gr.faithfulness_score,
                "unsupported_claims": gr.unsupported_claims,
            }

        citations_payload = [
            {
                "ref_id": c.ref_id,
                "document_title": c.document_title,
                "source_path": c.source_path,
                "source_url": c.source_url,
                "excerpt": c.excerpt,
                "relevance_score": c.relevance_score,
            }
            for c in cited.citations
        ]

        done_event = {
            "type": "done",
            "query_id": query_id,
            "citations": citations_payload,
            "guardrail": guardrail_payload,
            "latency_ms": timings,
        }
        yield f"data: {json.dumps(done_event)}\n\n"

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# WebSocket /query/ws
# ---------------------------------------------------------------------------


@router.websocket("/ws")
async def query_websocket(websocket: WebSocket) -> None:
    """Stream a RAG answer over a WebSocket connection.

    Protocol
    --------
    1. Client connects and sends a JSON payload matching ``QueryRequest``.
    2. Server streams raw token strings as individual text frames.
    3. Server sends a final JSON frame: ``{"type": "done", ...}`` with
       query_id, citations, and guardrail result.
    4. Server closes the connection.

    Args:
        websocket: Active WebSocket connection.
    """
    await websocket.accept()
    query_id = str(uuid.uuid4())

    try:
        raw = await websocket.receive_text()
        try:
            body = QueryRequest.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            await websocket.send_text(
                json.dumps({"type": "error", "message": f"Invalid request: {exc}"})
            )
            await websocket.close(code=1003)
            return

        logger.info(
            "ws_query_received",
            query_id=query_id,
            query_preview=body.query[:80],
        )

        settings = get_settings()
        timings: dict[str, float] = {}

        # ── Retrieve ────────────────────────────────────────────────────
        t = time.perf_counter()
        try:
            candidates = await _pipeline._get_retriever().retrieve(
                query=body.query, filters=body.filters
            )
        except RetrievalError:
            await websocket.send_text(
                json.dumps({"type": "error", "message": "No relevant documents found."})
            )
            await websocket.close()
            return
        timings["retrieve_ms"] = round((time.perf_counter() - t) * 1000, 2)

        if not candidates:
            await websocket.send_text(
                json.dumps({"type": "error", "message": "No relevant documents found."})
            )
            await websocket.close()
            return

        # ── Rerank + expand ─────────────────────────────────────────────
        top_n = body.top_k or settings.retrieval.rerank_top_n
        reranked = await _pipeline._get_reranker().rerank(body.query, candidates, top_n=top_n)
        expanded = await _pipeline._get_expander().expand(reranked)

        # ── Stream tokens ───────────────────────────────────────────────
        collected_tokens: list[str] = []
        t = time.perf_counter()
        try:
            token_stream = await _pipeline._get_generator().generate(
                query=body.query, context_nodes=expanded, stream=True
            )
            async for token in token_stream:  # type: ignore[union-attr]
                collected_tokens.append(token)
                await websocket.send_text(token)
        except Exception as exc:  # noqa: BLE001
            logger.error("ws_generation_failed", query_id=query_id, error=str(exc))
            await websocket.send_text(
                json.dumps({"type": "error", "message": "Generation failed."})
            )
            await websocket.close()
            return
        timings["generate_ms"] = round((time.perf_counter() - t) * 1000, 2)

        # ── Citations + guardrails ───────────────────────────────────────
        full_answer = "".join(collected_tokens)
        cited = _pipeline._citation_extractor.extract(full_answer, expanded)

        guardrail_payload: dict | None = None
        if body.run_guardrails:
            _, gr = await _pipeline._get_guardrail().check(
                answer=cited.answer, context_nodes=expanded
            )
            guardrail_payload = {
                "passed": gr.passed,
                "faithfulness_score": gr.faithfulness_score,
                "unsupported_claims": gr.unsupported_claims,
            }

        done_msg = {
            "type": "done",
            "query_id": query_id,
            "citations": [
                {
                    "ref_id": c.ref_id,
                    "document_title": c.document_title,
                    "excerpt": c.excerpt,
                    "relevance_score": c.relevance_score,
                }
                for c in cited.citations
            ],
            "guardrail": guardrail_payload,
            "latency_ms": timings,
        }
        await websocket.send_text(json.dumps(done_msg))

    except WebSocketDisconnect:
        logger.info("ws_client_disconnected", query_id=query_id)
    finally:
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass
