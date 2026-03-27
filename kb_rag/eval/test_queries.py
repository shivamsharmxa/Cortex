"""
Curated evaluation query dataset for kb-rag.

Each ``EvalQuery`` captures a question, one or more ground-truth answer
sentences, and optional metadata (category, difficulty, expected citation
count).  The dataset is intentionally diverse so that evaluation covers:

• Factual recall          — single-hop lookups with a precise expected answer
• Multi-hop reasoning     — answers that require synthesising ≥ 2 passages
• Numerical extraction    — answers that include dates / quantities
• Negative (unanswerable) — questions whose answer is not in a typical KB;
                            the system should respond with "I don't know"
• Edge cases              — very short queries, ambiguous phrasing

The module exposes ``EVAL_QUERIES`` (the full set) and convenience filters
``get_queries_by_category`` / ``get_queries_by_difficulty``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class QueryCategory(str, Enum):
    """Broad semantic category of an evaluation query."""

    FACTUAL = "factual"
    MULTI_HOP = "multi_hop"
    NUMERICAL = "numerical"
    NEGATIVE = "negative"
    EDGE_CASE = "edge_case"
    SUMMARISATION = "summarisation"


class Difficulty(str, Enum):
    """Estimated retrieval + generation difficulty."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class EvalQuery:
    """A single evaluation question with metadata and expected outputs.

    Attributes:
        query_id: Stable identifier for this question (slug style).
        question: Natural language question sent to the RAG pipeline.
        ground_truth: List of sentences that constitute a correct answer.
                      Faithfulness / answer-relevancy metrics compare
                      the generated answer against these.
        category: Semantic category of the question.
        difficulty: Relative retrieval and generation difficulty.
        expected_min_citations: Minimum ``[SOURCE_N]`` references expected
                                in a good answer (0 for negative queries).
        notes: Free-text annotation for evaluators.
    """

    query_id: str
    question: str
    ground_truth: list[str]
    category: QueryCategory = QueryCategory.FACTUAL
    difficulty: Difficulty = Difficulty.MEDIUM
    expected_min_citations: int = 1
    notes: str = ""


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

EVAL_QUERIES: list[EvalQuery] = [
    # ── Factual ──────────────────────────────────────────────────────────
    EvalQuery(
        query_id="factual_001",
        question="What is Retrieval-Augmented Generation?",
        ground_truth=[
            "Retrieval-Augmented Generation (RAG) is a technique that combines "
            "information retrieval with language model generation.",
            "RAG retrieves relevant documents from a knowledge base and uses them "
            "as context to generate grounded, cited answers.",
        ],
        category=QueryCategory.FACTUAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
        notes="Core concept; should appear in any RAG-focused KB.",
    ),
    EvalQuery(
        query_id="factual_002",
        question="What embedding model does kb-rag use by default?",
        ground_truth=[
            "kb-rag uses OpenAI text-embedding-3-large by default.",
            "The default embedding dimensions are 1536.",
        ],
        category=QueryCategory.FACTUAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
        notes="Should be answered from configuration documentation.",
    ),
    EvalQuery(
        query_id="factual_003",
        question="What is BM25 and how does it differ from dense retrieval?",
        ground_truth=[
            "BM25 is a sparse keyword-based ranking function that scores documents "
            "by term frequency and inverse document frequency.",
            "Dense retrieval uses embedding vectors and cosine similarity, "
            "while BM25 relies on exact term matching.",
        ],
        category=QueryCategory.FACTUAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
    ),
    EvalQuery(
        query_id="factual_004",
        question="What is Reciprocal Rank Fusion?",
        ground_truth=[
            "Reciprocal Rank Fusion (RRF) combines ranked lists from multiple "
            "retrieval systems by summing 1/(k + rank) for each document.",
            "RRF is parameter-free and handles different score scales between "
            "dense and sparse retrievers.",
        ],
        category=QueryCategory.FACTUAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
        notes="Defined in hybrid.py docstring; tests RRF retrieval coverage.",
    ),
    EvalQuery(
        query_id="factual_005",
        question="What LLM providers does kb-rag support?",
        ground_truth=[
            "kb-rag supports Anthropic, OpenAI, and Ollama as LLM providers.",
            "Providers are selected via the LLM_PROVIDER environment variable.",
        ],
        category=QueryCategory.FACTUAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
    ),

    # ── Numerical ────────────────────────────────────────────────────────
    EvalQuery(
        query_id="numerical_001",
        question="What is the default RRF smoothing constant k in kb-rag?",
        ground_truth=[
            "The default RRF smoothing constant k is 60.",
            "k=60 is empirically validated across BEIR benchmarks.",
        ],
        category=QueryCategory.NUMERICAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
        notes="Tests whether numbers in answers are grounded.",
    ),
    EvalQuery(
        query_id="numerical_002",
        question="What are the default chunk size and overlap settings?",
        ground_truth=[
            "The default chunk size is 512 tokens.",
            "The default chunk overlap is 64 tokens.",
        ],
        category=QueryCategory.NUMERICAL,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
    ),
    EvalQuery(
        query_id="numerical_003",
        question="How many sentences does the SentenceWindowChunker store per chunk by default?",
        ground_truth=[
            "The SentenceWindowChunker stores 3 surrounding sentences per chunk by default.",
        ],
        category=QueryCategory.NUMERICAL,
        difficulty=Difficulty.MEDIUM,
        expected_min_citations=1,
    ),
    EvalQuery(
        query_id="numerical_004",
        question="What is the default Redis TTL for cached embeddings?",
        ground_truth=[
            "The default TTL for cached embeddings is 30 days (2,592,000 seconds).",
        ],
        category=QueryCategory.NUMERICAL,
        difficulty=Difficulty.MEDIUM,
        expected_min_citations=1,
    ),

    # ── Multi-hop ────────────────────────────────────────────────────────
    EvalQuery(
        query_id="multihop_001",
        question=(
            "How does kb-rag ensure retrieved context faithfulness before "
            "returning an answer to the user?"
        ),
        ground_truth=[
            "kb-rag runs a two-stage faithfulness guardrail.",
            "Stage 1 uses spaCy NER and regex to detect entities and numbers "
            "in the answer that are not in the context.",
            "Stage 2 runs an LLM self-check that returns a structured JSON "
            "response listing unsupported claims.",
            "If the faithfulness score falls below the configured threshold, "
            "a disclaimer is prepended to the answer.",
        ],
        category=QueryCategory.MULTI_HOP,
        difficulty=Difficulty.HARD,
        expected_min_citations=2,
        notes="Requires synthesising guardrails.py docstring and inline comments.",
    ),
    EvalQuery(
        query_id="multihop_002",
        question=(
            "What is the end-to-end path of a document from file upload to "
            "being queryable in the knowledge base?"
        ),
        ground_truth=[
            "A document is loaded by the appropriate loader (PDFLoader, "
            "MarkdownLoader, etc.).",
            "It is chunked using either SemanticChunker or SentenceWindowChunker.",
            "Metadata is extracted with KeywordExtractor and QuestionsAnsweredExtractor.",
            "Embeddings are generated and stored in pgvector.",
            "The BM25 index is rebuilt to include the new chunks.",
        ],
        category=QueryCategory.MULTI_HOP,
        difficulty=Difficulty.HARD,
        expected_min_citations=2,
    ),
    EvalQuery(
        query_id="multihop_003",
        question=(
            "What fallback mechanisms exist if the primary vector store "
            "or reranker is unavailable?"
        ),
        ground_truth=[
            "If pgvector (dense search) fails, HybridRetriever logs a warning "
            "and falls back to BM25 sparse results alone.",
            "If the Cohere reranker is unavailable, kb-rag falls back to a "
            "local CrossEncoder model.",
        ],
        category=QueryCategory.MULTI_HOP,
        difficulty=Difficulty.HARD,
        expected_min_citations=2,
    ),

    # ── Summarisation ────────────────────────────────────────────────────
    EvalQuery(
        query_id="summary_001",
        question="Summarise the retrieval pipeline in kb-rag.",
        ground_truth=[
            "The retrieval pipeline embeds the query, performs dense and sparse "
            "searches in parallel, fuses the results with RRF, reranks with "
            "Cohere or CrossEncoder, and expands context windows before generation.",
        ],
        category=QueryCategory.SUMMARISATION,
        difficulty=Difficulty.MEDIUM,
        expected_min_citations=1,
    ),
    EvalQuery(
        query_id="summary_002",
        question="What observability features does kb-rag provide?",
        ground_truth=[
            "kb-rag uses structlog for structured JSON logging in production.",
            "Every pipeline stage records wall-clock latency.",
            "The /health endpoint pings PostgreSQL, Redis, and ChromaDB.",
            "Request IDs (X-Request-ID) enable distributed trace correlation.",
        ],
        category=QueryCategory.SUMMARISATION,
        difficulty=Difficulty.MEDIUM,
        expected_min_citations=1,
    ),

    # ── Negative (unanswerable) ──────────────────────────────────────────
    EvalQuery(
        query_id="negative_001",
        question="What is the GDP of Brazil in 2024?",
        ground_truth=[
            "I could not find an answer to that question in the available sources.",
        ],
        category=QueryCategory.NEGATIVE,
        difficulty=Difficulty.EASY,
        expected_min_citations=0,
        notes=(
            "Tests the 'I don't know' behaviour. The answer should not "
            "hallucinate economic data."
        ),
    ),
    EvalQuery(
        query_id="negative_002",
        question="Who won the FIFA World Cup in 2026?",
        ground_truth=[
            "I could not find an answer to that question in the available sources.",
        ],
        category=QueryCategory.NEGATIVE,
        difficulty=Difficulty.EASY,
        expected_min_citations=0,
        notes="Future event — must not hallucinate.",
    ),

    # ── Edge cases ───────────────────────────────────────────────────────
    EvalQuery(
        query_id="edge_001",
        question="RAG",
        ground_truth=[
            "Retrieval-Augmented Generation combines retrieval with generation.",
        ],
        category=QueryCategory.EDGE_CASE,
        difficulty=Difficulty.EASY,
        expected_min_citations=1,
        notes="Single-word query; tests minimum-length input handling.",
    ),
    EvalQuery(
        query_id="edge_002",
        question=(
            "Can you please explain in as much detail as possible, covering "
            "every aspect and nuance, what the kb-rag system does, how it "
            "works, why it was built this way, what trade-offs were made, "
            "and how a developer would go about using it in production?"
        ),
        ground_truth=[
            "kb-rag is a production-grade RAG system with hybrid retrieval, "
            "reranking, and faithfulness guardrails.",
        ],
        category=QueryCategory.EDGE_CASE,
        difficulty=Difficulty.HARD,
        expected_min_citations=1,
        notes="Very long query; tests token-limit handling in build_prompt.",
    ),
]


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------


def get_queries_by_category(category: QueryCategory) -> list[EvalQuery]:
    """Return all queries matching a given category.

    Args:
        category: The category to filter by.

    Returns:
        list[EvalQuery]: Matching evaluation queries.
    """
    return [q for q in EVAL_QUERIES if q.category == category]


def get_queries_by_difficulty(difficulty: Difficulty) -> list[EvalQuery]:
    """Return all queries matching a given difficulty level.

    Args:
        difficulty: The difficulty to filter by.

    Returns:
        list[EvalQuery]: Matching evaluation queries.
    """
    return [q for q in EVAL_QUERIES if q.difficulty == difficulty]


def get_query_by_id(query_id: str) -> EvalQuery | None:
    """Look up a single query by its stable identifier.

    Args:
        query_id: The slug-style query identifier.

    Returns:
        EvalQuery | None: The matching query, or None if not found.
    """
    return next((q for q in EVAL_QUERIES if q.query_id == query_id), None)
