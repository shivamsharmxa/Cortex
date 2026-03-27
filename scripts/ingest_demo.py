"""
Demo ingestion + query script for kb-rag.

Creates a small in-memory Markdown document, ingests it through the full
pipeline (chunk → embed → store → BM25 index), then runs a sample query
and prints the answer with citations.

Use this as a smoke test after standing up the Docker stack:

    docker compose up -d
    cp .env.example .env          # fill in your API keys
    poetry run python scripts/ingest_demo.py

Expected output (abbreviated):
    [demo] Ingesting demo document…
    [demo] Ingested 1 document → N chunks
    [demo] Running query: "What is Retrieval-Augmented Generation?"
    [demo] Answer: Retrieval-Augmented Generation (RAG) is … [SOURCE_1]
    [demo] Citations:
      [1] Demo: kb-rag Overview  (score: 0.9xxx)
    [demo] Done ✓

Exit codes
----------
    0 — pipeline ran end-to-end without errors
    1 — pipeline error (check DB / Redis connectivity and API keys)
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

# Ensure project root is importable when running the script directly
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_DEMO_MARKDOWN = """\
---
title: "Demo: kb-rag Overview"
author: "kb-rag demo"
---

# What is kb-rag?

kb-rag is a production-grade Personal Knowledge Base RAG system built with
LlamaIndex, FastAPI, PostgreSQL + pgvector, and Redis.

## Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) is a technique that combines information
retrieval with language model generation. Instead of relying solely on the
model's training data, RAG retrieves relevant passages from a knowledge base
and uses them as grounded context when generating answers.

## Hybrid Retrieval

kb-rag uses hybrid retrieval: dense vector search (pgvector with HNSW index)
combined with sparse BM25 keyword search. The results are fused using
Reciprocal Rank Fusion (RRF, k=60), which consistently outperforms simple
score interpolation on standard retrieval benchmarks.

## Faithfulness Guardrails

Before returning an answer, kb-rag runs a two-stage faithfulness check:
1. A fast NER + regex pass that flags named entities and numbers not found
   in the retrieved context.
2. An LLM self-check that identifies specific unsupported claims and returns
   a structured JSON response.

If the faithfulness score falls below the configured threshold (default 0.85),
a warning disclaimer is prepended to the answer.

## Supported LLM Providers

kb-rag supports Anthropic (claude-sonnet-4-6), OpenAI (gpt-4o), and Ollama
(local models such as llama3 and mistral) via LlamaIndex LLM adapters.
"""

_DEMO_QUERY = "What is Retrieval-Augmented Generation?"


async def run_demo() -> int:
    """Run the end-to-end demo pipeline.

    Returns:
        int: Exit code — 0 on success, 1 on failure.
    """
    from kb_rag.config import get_settings
    from kb_rag.embeddings.embedder import EmbedderFactory
    from kb_rag.generation.citations import CitationExtractor
    from kb_rag.generation.generator import RAGGenerator
    from kb_rag.generation.guardrails import FaithfulnessGuard
    from kb_rag.ingestion.chunker import ChunkerFactory
    from kb_rag.ingestion.loaders import MarkdownLoader
    from kb_rag.ingestion.metadata import MetadataExtractor
    from kb_rag.retrieval.context_window import ContextWindowExpander
    from kb_rag.retrieval.hybrid import HybridRetriever
    from kb_rag.retrieval.reranker import RerankerFactory
    from kb_rag.storage.bm25_store import BM25Store
    from kb_rag.storage.vector_store import VectorStore, _get_engine
    from sqlalchemy.ext.asyncio import async_sessionmaker

    settings = get_settings()

    # ── 1. Write demo Markdown to a temp file ─────────────────────────────
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(_DEMO_MARKDOWN)
        demo_path = fh.name

    print(f"[demo] Ingesting demo document from {demo_path} …")

    try:
        # ── 2. Load ───────────────────────────────────────────────────────
        loader = MarkdownLoader()
        documents = await loader.load(demo_path)

        if not documents:
            print("[demo] ERROR: loader returned no documents.", file=sys.stderr)
            return 1

        # ── 3. Chunk ──────────────────────────────────────────────────────
        chunker = ChunkerFactory.get(settings.embedding.model_name)
        all_nodes = []
        for doc in documents:
            all_nodes.extend(chunker.chunk(doc))

        print(f"[demo]   → {len(all_nodes)} chunks produced")

        # ── 4. Metadata ───────────────────────────────────────────────────
        extractor = MetadataExtractor()
        all_nodes = await extractor.aextract(all_nodes)

        # ── 5. Embed ──────────────────────────────────────────────────────
        embedder = EmbedderFactory.get()
        texts = [n.get_content() for n in all_nodes]
        embeddings = await embedder.embed_texts(texts)

        # ── 6. Upsert to vector store ─────────────────────────────────────
        vector_store = VectorStore()
        doc_meta = documents[0].metadata or {}
        doc_meta.setdefault("title", "Demo: kb-rag Overview")
        doc_meta.setdefault("source_type", "markdown")

        import uuid
        document_id = await vector_store.upsert_document(
            source_path=demo_path,
            source_url=None,
            content_hash=doc_meta.get("content_hash", str(uuid.uuid4())),
            metadata=doc_meta,
        )

        chunk_rows = []
        for i, (node, emb) in enumerate(zip(all_nodes, embeddings)):
            meta = dict(doc_meta)
            meta.update(node.metadata or {})
            meta["chunk_index"] = i
            chunk_rows.append({
                "chunk_index": i,
                "content": node.get_content(),
                "embedding": emb,
                "metadata": meta,
            })

        await vector_store.upsert_chunks(document_id, chunk_rows)
        print(f"[demo]   → stored {len(chunk_rows)} chunks (document_id={document_id})")

        # ── 7. Rebuild BM25 ───────────────────────────────────────────────
        engine = _get_engine()
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        bm25 = BM25Store()
        await bm25.rebuild_from_db(session_factory)
        print("[demo]   → BM25 index rebuilt")

        # ── 8. Query ──────────────────────────────────────────────────────
        print(f"\n[demo] Running query: \"{_DEMO_QUERY}\"")

        retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            bm25_store=bm25,
        )
        candidates = await retriever.retrieve(_DEMO_QUERY)

        if not candidates:
            print("[demo] WARNING: retrieval returned no candidates.")
            return 1

        reranker = RerankerFactory.get()
        reranked = await reranker.rerank(_DEMO_QUERY, candidates, top_n=settings.retrieval.rerank_top_n)

        expander = ContextWindowExpander(vector_store=vector_store)
        expanded = await expander.expand(reranked)

        generator = RAGGenerator()
        raw_answer: str = await generator.generate(  # type: ignore[assignment]
            query=_DEMO_QUERY,
            context_nodes=expanded,
            stream=False,
        )

        cited = CitationExtractor().extract(raw_answer, expanded)

        guardrail = FaithfulnessGuard()
        final_answer, gr = await guardrail.check(cited.answer, expanded)

        # ── 9. Print results ──────────────────────────────────────────────
        print(f"\n[demo] Answer:\n{final_answer}\n")

        if cited.citations:
            print("[demo] Citations:")
            for c in cited.citations:
                print(f"  [{c.ref_id}] {c.document_title}  (score: {c.relevance_score:.4f})")

        print(
            f"\n[demo] Guardrail: passed={gr.passed}  "
            f"faithfulness={gr.faithfulness_score:.2f}"
        )
        print("\n[demo] Done ✓")
        return 0

    except Exception as exc:  # noqa: BLE001
        print(f"\n[demo] ERROR: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1

    finally:
        Path(demo_path).unlink(missing_ok=True)


def main() -> None:
    """Synchronous entry point."""
    sys.exit(asyncio.run(run_demo()))


if __name__ == "__main__":
    main()
