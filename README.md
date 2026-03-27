# kb-rag

A production-grade Personal Knowledge Base RAG (Retrieval-Augmented Generation) system.

Ingest PDFs, Markdown files, web pages, and Notion exports into a hybrid vector + keyword index. Query them with a grounded, cited answer backed by faithfulness guardrails.

---

## Architecture

```
Documents (PDF / MD / Web / Notion)
        │
        ▼
  ┌─────────────┐    ┌──────────────────┐
  │   Loaders   │───▶│  Chunker         │  SemanticChunker
  └─────────────┘    │  (LlamaIndex)    │  SentenceWindowChunker
                     └────────┬─────────┘
                              │
                     ┌────────▼─────────┐
                     │  Metadata        │  KeywordExtractor
                     │  Extractor       │  QuestionsAnsweredExtractor
                     └────────┬─────────┘
                              │
               ┌──────────────▼──────────────┐
               │         Embedder             │  OpenAI / HuggingFace
               │   (Redis cache, 30-day TTL)  │
               └───────┬──────────────────────┘
                       │
          ┌────────────▼────────────┐
          │      Vector Store        │  pgvector (HNSW, cosine)
          │      BM25 Store          │  rank-bm25 + Redis snapshot
          └────────────┬────────────┘
                       │
              ┌────────▼────────┐
              │  HybridRetriever │  dense + sparse → RRF (k=60)
              └────────┬────────┘
                       │
              ┌────────▼────────┐
              │    Reranker      │  Cohere → CrossEncoder fallback
              └────────┬────────┘
                       │
          ┌────────────▼────────────┐
          │  ContextWindowExpander   │  sentence_window / adjacent chunks
          └────────────┬────────────┘
                       │
              ┌────────▼────────┐
              │   RAGGenerator   │  Anthropic / OpenAI / Ollama
              └────────┬────────┘
                       │
          ┌────────────▼────────────┐
          │  CitationExtractor       │  [SOURCE_N] → Citation objects
          └────────────┬────────────┘
                       │
          ┌────────────▼────────────┐
          │  FaithfulnessGuard       │  spaCy NER + LLM self-check
          └────────────┬────────────┘
                       │
                    Answer + Citations
```

---

## Quick Start

### 1. Prerequisites

- Docker + Docker Compose
- Python 3.11+
- Poetry

### 2. Start infrastructure

```bash
docker compose up -d
```

This starts PostgreSQL 16 (pgvector), Redis 7, and ChromaDB.

### 3. Install dependencies

```bash
poetry install
```

### 4. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your API keys:

| Variable | Required | Description |
|---|---|---|
| `LLM_ANTHROPIC_API_KEY` | Yes (Anthropic) | Anthropic API key |
| `LLM_OPENAI_API_KEY` | Yes (OpenAI) | OpenAI API key |
| `EMBEDDING_OPENAI_API_KEY` | Yes (OpenAI embed) | OpenAI API key for embeddings |
| `RETRIEVAL_COHERE_API_KEY` | No | Cohere rerank (falls back to CrossEncoder) |
| `LLAMA_PARSE_API_KEY` | No | LlamaParse cloud (falls back to Unstructured) |

### 5. Run database migrations

```bash
poetry run alembic upgrade head
```

### 6. Smoke test with the demo script

```bash
poetry run python scripts/ingest_demo.py
```

This ingests a small built-in Markdown document and runs a sample query end-to-end.

### 7. Start the API server

```bash
poetry run kb-rag-api
# or
poetry run uvicorn kb_rag.api.main:app --reload
```

API docs at [http://localhost:8080/docs](http://localhost:8080/docs)

### 8. Start the background worker

```bash
poetry run kb-rag-worker
# or
poetry run arq kb_rag.tasks.worker.WorkerSettings
```

---

## API Reference

### Ingest a document

```bash
# Ingest a local PDF
curl -X POST http://localhost:8080/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type": "pdf", "source_path": "/absolute/path/to/file.pdf"}'

# Ingest a web page
curl -X POST http://localhost:8080/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type": "web", "source_url": "https://example.com/article"}'
```

Response:
```json
{"job_id": "abc-123", "status": "pending", "message": "..."}
```

### Poll job status

```bash
curl http://localhost:8080/ingest/jobs/abc-123
```

### Query the knowledge base

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Retrieval-Augmented Generation?"}'
```

Response includes `answer`, `citations`, `source_nodes`, and `guardrail` fields.

### Streaming query (SSE)

```bash
curl -X POST http://localhost:8080/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain hybrid retrieval."}' \
  --no-buffer
```

### WebSocket streaming

```
ws://localhost:8080/query/ws
# Send: {"query": "Your question here"}
# Receive: token strings, then {"type": "done", "citations": [...]}
```

### List / manage sources

```bash
# List all documents
curl http://localhost:8080/sources

# Get document with chunks
curl http://localhost:8080/sources/<document_id>

# Delete a document
curl -X DELETE http://localhost:8080/sources/<document_id>
```

### Health check

```bash
curl http://localhost:8080/health
```

### Prometheus metrics

```bash
curl http://localhost:8080/metrics
```

---

## File Watcher (auto-ingest)

Drop files into the watched directory and they are ingested automatically:

```bash
# Start the watcher (configured via WATCHER_WATCH_DIRECTORY in .env)
WATCHER_WATCH_DIRECTORY=./watched_docs poetry run python -c "
import asyncio
from kb_rag.ingestion.watcher import FileWatcher
watcher = FileWatcher()
asyncio.run(watcher.start())
"
```

---

## Evaluation

Run the built-in RAGAS evaluation suite against your knowledge base:

```bash
# Run all 18 queries
poetry run kb-rag-eval

# Run only factual queries
poetry run kb-rag-eval --category factual

# Assert CI thresholds (exits 1 if breached)
poetry run kb-rag-eval --min-faithfulness 0.8 --min-answer-relevancy 0.7

# Skip RAGAS (faster — guardrail metrics only)
poetry run kb-rag-eval --no-ragas
```

Results are saved to `eval/results/eval_<run_id>.json` and printed as a Markdown table.

---

## Configuration Reference

All settings are loaded from environment variables (or `.env`). Prefix rules:

| Group | Env prefix | Key settings |
|---|---|---|
| Database | `POSTGRES_` | `HOST`, `PORT`, `USER`, `PASSWORD`, `DB` |
| Redis | `REDIS_` | `HOST`, `PORT`, `PASSWORD`, `DB` |
| Embedding | `EMBEDDING_` | `PROVIDER`, `MODEL_NAME`, `DIMENSIONS`, `OPENAI_API_KEY` |
| LLM | `LLM_` | `PROVIDER`, `MODEL`, `TEMPERATURE`, `MAX_TOKENS`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` |
| Retrieval | `RETRIEVAL_` | `TOP_K_DENSE`, `TOP_K_SPARSE`, `RERANK_TOP_N`, `RRF_K`, `CHUNKER_STRATEGY` |
| Guardrails | `GUARDRAIL_` | `FAITHFULNESS_THRESHOLD`, `ENABLE_FAST_CHECK`, `ENABLE_LLM_CHECK` |
| API | `API_` | `HOST`, `PORT`, `DEBUG`, `CORS_ORIGINS` |
| Watcher | `WATCHER_` | `WATCH_DIRECTORY`, `DEBOUNCE_SECONDS`, `FILE_EXTENSIONS` |
| ChromaDB | `CHROMA_` | `HOST`, `PORT`, `USE_AS_PRIMARY` |
| LlamaParse | `LLAMA_PARSE_` | `API_KEY`, `RESULT_TYPE` |

---

## Development

### Run unit tests

```bash
poetry run pytest tests/unit/ -v
```

### Run integration tests (requires Docker stack)

```bash
docker compose up -d
poetry run pytest tests/integration/ -v -m integration
```

### Code quality

```bash
poetry run ruff check kb_rag/          # lint
poetry run black kb_rag/ --check       # format check
poetry run mypy kb_rag/                # type check
```

### Database migrations

```bash
# Create a new migration
poetry run alembic revision --autogenerate -m "describe change"

# Apply migrations
poetry run alembic upgrade head

# Rollback one step
poetry run alembic downgrade -1
```

---

## Project Structure

```
kb_rag/
├── api/                  FastAPI app, routes, schemas, middleware
├── embeddings/           OpenAI + HuggingFace embedders, Redis cache
├── eval/                 RAGAS evaluation harness + test query dataset
├── generation/           RAGGenerator, CitationExtractor, FaithfulnessGuard
├── ingestion/            Loaders, parser, chunker, metadata extractor, watcher
├── observability/        structlog configuration, Prometheus metrics
├── retrieval/            HybridRetriever, reranker, context window expander
├── storage/              VectorStore (pgvector), BM25Store, ChromaStore, ORM models
└── tasks/                ARQ background worker + dead-letter queue

tests/
├── unit/                 23 modules — all pipeline components mocked
└── integration/          End-to-end tests against live Docker services

scripts/
├── ingest_demo.py        Smoke test / quick-start demo
└── run_eval.py           Evaluation CLI runner

alembic/
└── versions/             001_initial_schema.py — documents + chunks + HNSW index
```

---

## Dead-Letter Queue

Failed ingestion jobs (after 3 retries) are pushed to Redis list `kb-rag:dlq`.

Inspect failures:

```bash
redis-cli LRANGE kb-rag:dlq 0 -1
```

Replay a failed job by re-submitting it via `POST /ingest` with the same parameters.

---

## License

MIT
