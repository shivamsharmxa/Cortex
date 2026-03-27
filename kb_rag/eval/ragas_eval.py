"""
RAGAS-based evaluation harness for kb-rag.

What is evaluated
-----------------
Each ``EvalQuery`` is passed through the full kb-rag pipeline (retrieve →
rerank → expand → generate → guardrail → cite).  The resulting answer plus
the retrieved contexts are fed into RAGAS to compute four standard metrics:

    faithfulness        — are all claims in the answer supported by context?
    answer_relevancy    — does the answer address the question?
    context_precision   — are the top-ranked chunks actually relevant?
    context_recall      — do the retrieved chunks cover the ground truth?

RAGAS requires an LLM and an embedder for its own internal scoring; we reuse
the same providers configured for kb-rag so no additional credentials are
needed.

Output
------
Results are written to ``eval/results/<run_id>.json`` (machine-readable) and
printed as a Markdown table to stdout.  The summary ``EvalSummary`` dataclass
is also returned from ``run_evaluation`` so callers can assert on thresholds
in CI.

Usage
-----
    # Run programmatically:
    from kb_rag.eval.ragas_eval import run_evaluation
    from kb_rag.eval.test_queries import EVAL_QUERIES

    summary = await run_evaluation(EVAL_QUERIES[:5])

    # Or via the CLI runner:
    python scripts/run_eval.py --limit 10 --category factual
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import structlog

from kb_rag.config import get_settings
from kb_rag.eval.test_queries import EvalQuery
from kb_rag.generation.citations import CitationExtractor
from kb_rag.generation.generator import RAGGenerator
from kb_rag.generation.guardrails import FaithfulnessGuard
from kb_rag.retrieval.context_window import ContextWindowExpander
from kb_rag.retrieval.hybrid import HybridRetriever
from kb_rag.retrieval.reranker import RerankerFactory
from kb_rag.storage.bm25_store import BM25Store
from kb_rag.storage.vector_store import SearchResult, VectorStore

logger = structlog.get_logger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent.parent / "eval" / "results"


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class QueryEvalResult:
    """Evaluation outcome for a single query.

    Attributes:
        query_id: Identifier from ``EvalQuery``.
        question: The question text.
        answer: Generated answer (possibly with disclaimer prepended).
        ground_truth: Expected answer sentences from the dataset.
        contexts: Content of retrieved chunks passed to the LLM.
        faithfulness: RAGAS faithfulness score (0.0 – 1.0).
        answer_relevancy: RAGAS answer relevancy score.
        context_precision: RAGAS context precision score.
        context_recall: RAGAS context recall score.
        guardrail_passed: Whether the kb-rag guardrail passed.
        guardrail_score: kb-rag internal faithfulness score.
        citation_count: Number of [SOURCE_N] citations in the answer.
        latency_ms: Total pipeline wall-clock time in milliseconds.
        error: Error message if the pipeline raised an exception.
    """

    query_id: str
    question: str
    answer: str
    ground_truth: list[str]
    contexts: list[str]
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    guardrail_passed: bool | None = None
    guardrail_score: float | None = None
    citation_count: int = 0
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class EvalSummary:
    """Aggregated metrics across all evaluated queries.

    Attributes:
        run_id: UUID for this evaluation run.
        evaluated_at: ISO-8601 timestamp string.
        total_queries: Number of queries attempted.
        failed_queries: Number of queries that raised pipeline errors.
        mean_faithfulness: Mean RAGAS faithfulness across all queries.
        mean_answer_relevancy: Mean RAGAS answer relevancy.
        mean_context_precision: Mean RAGAS context precision.
        mean_context_recall: Mean RAGAS context recall.
        mean_guardrail_score: Mean kb-rag internal faithfulness score.
        guardrail_pass_rate: Fraction of queries where guardrail passed.
        mean_citation_count: Mean citations per answer.
        mean_latency_ms: Mean pipeline latency per query.
        results: Per-query results.
    """

    run_id: str
    evaluated_at: str
    total_queries: int
    failed_queries: int
    mean_faithfulness: float | None
    mean_answer_relevancy: float | None
    mean_context_precision: float | None
    mean_context_recall: float | None
    mean_guardrail_score: float | None
    guardrail_pass_rate: float | None
    mean_citation_count: float
    mean_latency_ms: float
    results: list[QueryEvalResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------


def _build_pipeline() -> dict[str, Any]:
    """Construct all pipeline components once for the evaluation run.

    Returns:
        dict: Keyed component instances (retriever, reranker, expander,
              generator, citation_extractor, guardrail).
    """
    vector_store = VectorStore()
    bm25_store = BM25Store()

    from kb_rag.embeddings.embedder import EmbedderFactory

    embedder = EmbedderFactory.get()

    return {
        "retriever": HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            bm25_store=bm25_store,
        ),
        "reranker": RerankerFactory.get(),
        "expander": ContextWindowExpander(vector_store=vector_store),
        "generator": RAGGenerator(),
        "citation_extractor": CitationExtractor(),
        "guardrail": FaithfulnessGuard(),
    }


async def _run_single_query(
    query: EvalQuery,
    pipeline: dict[str, Any],
) -> QueryEvalResult:
    """Run one query through the full pipeline and record the result.

    Args:
        query: Evaluation query with expected answer.
        pipeline: Pre-built component dict from ``_build_pipeline``.

    Returns:
        QueryEvalResult: Populated result (error field set on failure).
    """
    settings = get_settings()
    t_start = time.perf_counter()

    result = QueryEvalResult(
        query_id=query.query_id,
        question=query.question,
        answer="",
        ground_truth=query.ground_truth,
        contexts=[],
    )

    try:
        # Retrieve
        candidates: list[SearchResult] = await pipeline["retriever"].retrieve(
            query=query.question
        )
        if not candidates:
            result.answer = (
                "I could not find an answer to that question in the available sources."
            )
            result.latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return result

        # Rerank + expand
        reranked = await pipeline["reranker"].rerank(
            query.question, candidates, top_n=settings.retrieval.rerank_top_n
        )
        expanded = await pipeline["expander"].expand(reranked)

        # Store context text for RAGAS
        result.contexts = [node.content for node in expanded]

        # Generate
        raw_answer: str = await pipeline["generator"].generate(
            query=query.question,
            context_nodes=expanded,
            stream=False,
        )  # type: ignore[assignment]

        # Citations
        cited_response = pipeline["citation_extractor"].extract(raw_answer, expanded)
        result.citation_count = len(cited_response.cited_indices)

        # Guardrails
        final_answer, gr = await pipeline["guardrail"].check(
            answer=cited_response.answer,
            context_nodes=expanded,
        )
        result.answer = final_answer
        result.guardrail_passed = gr.passed
        result.guardrail_score = round(gr.faithfulness_score, 4)

    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        logger.warning(
            "eval_query_failed",
            query_id=query.query_id,
            error=str(exc),
        )

    result.latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
    return result


# ---------------------------------------------------------------------------
# RAGAS scoring
# ---------------------------------------------------------------------------


def _score_with_ragas(results: list[QueryEvalResult]) -> list[QueryEvalResult]:
    """Apply RAGAS metrics to all results that have a non-empty answer.

    RAGAS is imported lazily so the module can still be imported even if the
    ``ragas`` package is not installed (it's an optional dev dependency).

    Args:
        results: List of pipeline results to score.

    Returns:
        list[QueryEvalResult]: Same list with RAGAS fields populated.
    """
    try:
        import pandas as pd  # type: ignore[import]
        from datasets import Dataset  # type: ignore[import]
        from ragas import evaluate  # type: ignore[import]
        from ragas.metrics import (  # type: ignore[import]
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        logger.warning(
            "ragas_not_installed",
            message=(
                "Install ragas and datasets to enable RAGAS scoring: "
                "pip install ragas datasets"
            ),
        )
        return results

    # Only score results that completed without error
    scorable = [r for r in results if not r.error and r.answer and r.contexts]
    if not scorable:
        return results

    dataset = Dataset.from_dict(
        {
            "question": [r.question for r in scorable],
            "answer": [r.answer for r in scorable],
            "contexts": [r.contexts for r in scorable],
            "ground_truth": [" ".join(r.ground_truth) for r in scorable],
        }
    )

    settings = get_settings()
    llm_provider = settings.llm.provider.value
    embed_model = settings.embedding.model_name

    try:
        # Build RAGAS LLM / embeddings wrappers from the same providers
        ragas_llm, ragas_embeddings = _build_ragas_wrappers(llm_provider, settings)
        eval_result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            raise_exceptions=False,
        )
        scores_df: pd.DataFrame = eval_result.to_pandas()
    except Exception as exc:  # noqa: BLE001
        logger.warning("ragas_scoring_failed", error=str(exc))
        return results

    # Map scores back to result objects
    for i, res in enumerate(scorable):
        if i < len(scores_df):
            row = scores_df.iloc[i]
            res.faithfulness = _safe_float(row.get("faithfulness"))
            res.answer_relevancy = _safe_float(row.get("answer_relevancy"))
            res.context_precision = _safe_float(row.get("context_precision"))
            res.context_recall = _safe_float(row.get("context_recall"))

    return results


def _build_ragas_wrappers(
    llm_provider: str,
    settings: Any,
) -> tuple[Any, Any]:
    """Construct RAGAS-compatible LLM and embedding wrappers.

    RAGAS supports LangChain-style interfaces.  We build minimal wrappers
    that delegate to the same providers configured for kb-rag.

    Args:
        llm_provider: Provider string (``'anthropic'``, ``'openai'``, ``'ollama'``).
        settings: Application settings object.

    Returns:
        tuple: (ragas_llm, ragas_embeddings) — may be None if the provider
               wrapper cannot be built (RAGAS will use its defaults).
    """
    ragas_llm = None
    ragas_embeddings = None

    try:
        if llm_provider == "openai":
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings  # type: ignore[import]

            ragas_llm = ChatOpenAI(
                model=settings.llm.model,
                api_key=settings.llm.openai_api_key,
            )
            ragas_embeddings = OpenAIEmbeddings(
                model=settings.embedding.model_name,
                api_key=settings.embedding.openai_api_key,
            )
        elif llm_provider == "anthropic":
            from langchain_anthropic import ChatAnthropic  # type: ignore[import]
            from langchain_openai import OpenAIEmbeddings  # type: ignore[import]

            ragas_llm = ChatAnthropic(
                model=settings.llm.model,
                api_key=settings.llm.anthropic_api_key,
            )
            # RAGAS answer_relevancy requires an embedding model;
            # fall back to OpenAI embeddings if key is available
            if settings.embedding.openai_api_key:
                ragas_embeddings = OpenAIEmbeddings(
                    api_key=settings.embedding.openai_api_key
                )
    except ImportError:
        logger.warning(
            "langchain_wrappers_unavailable",
            message="Install langchain-openai or langchain-anthropic for custom RAGAS LLM.",
        )

    return ragas_llm, ragas_embeddings


def _safe_float(value: Any) -> float | None:
    """Convert a value to float, returning None on failure.

    Args:
        value: Anything from a DataFrame cell.

    Returns:
        float | None: Numeric value or None.
    """
    try:
        f = float(value)
        return round(f, 4) if f == f else None  # NaN check
    except (TypeError, ValueError):
        return None


def _mean(values: list[float | None]) -> float | None:
    """Compute mean of non-None values, returning None if all are None.

    Args:
        values: Possibly-None float values.

    Returns:
        float | None: Mean or None.
    """
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


async def run_evaluation(
    queries: list[EvalQuery],
    *,
    run_ragas: bool = True,
    save_results: bool = True,
    concurrency: int = 3,
) -> EvalSummary:
    """Run the full evaluation suite and return an ``EvalSummary``.

    Queries are executed concurrently up to ``concurrency`` at a time to
    bound LLM API usage.

    Args:
        queries: List of queries to evaluate.
        run_ragas: If True, compute RAGAS metrics after pipeline runs.
        save_results: If True, write results JSON to ``eval/results/``.
        concurrency: Maximum concurrent pipeline queries.

    Returns:
        EvalSummary: Aggregated evaluation metrics and per-query results.
    """
    run_id = str(uuid.uuid4())[:8]
    evaluated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    logger.info(
        "eval_started",
        run_id=run_id,
        query_count=len(queries),
        run_ragas=run_ragas,
        concurrency=concurrency,
    )

    pipeline = _build_pipeline()
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(q: EvalQuery) -> QueryEvalResult:
        async with semaphore:
            return await _run_single_query(q, pipeline)

    results: list[QueryEvalResult] = await asyncio.gather(
        *[_bounded(q) for q in queries]
    )

    # Apply RAGAS scoring
    if run_ragas:
        results = _score_with_ragas(results)

    # Aggregate
    failed = sum(1 for r in results if r.error)
    summary = EvalSummary(
        run_id=run_id,
        evaluated_at=evaluated_at,
        total_queries=len(results),
        failed_queries=failed,
        mean_faithfulness=_mean([r.faithfulness for r in results]),
        mean_answer_relevancy=_mean([r.answer_relevancy for r in results]),
        mean_context_precision=_mean([r.context_precision for r in results]),
        mean_context_recall=_mean([r.context_recall for r in results]),
        mean_guardrail_score=_mean([r.guardrail_score for r in results]),
        guardrail_pass_rate=_mean(
            [1.0 if r.guardrail_passed else 0.0 for r in results if r.guardrail_passed is not None]
        ),
        mean_citation_count=round(
            sum(r.citation_count for r in results) / max(len(results), 1), 2
        ),
        mean_latency_ms=round(
            sum(r.latency_ms for r in results) / max(len(results), 1), 2
        ),
        results=results,
    )

    if save_results:
        _save_results(summary, run_id)

    _print_summary(summary)

    logger.info(
        "eval_complete",
        run_id=run_id,
        mean_faithfulness=summary.mean_faithfulness,
        mean_answer_relevancy=summary.mean_answer_relevancy,
        failed_queries=failed,
    )

    return summary


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _save_results(summary: EvalSummary, run_id: str) -> None:
    """Write the evaluation summary to a JSON file.

    Args:
        summary: Completed evaluation summary.
        run_id: Short run identifier used in the filename.
    """
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _RESULTS_DIR / f"eval_{run_id}.json"

    payload = asdict(summary)
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("eval_results_saved", path=str(out_path))


def _print_summary(summary: EvalSummary) -> None:
    """Print a Markdown table summarising per-query and aggregate metrics.

    Args:
        summary: Completed evaluation summary.
    """
    _pad = lambda s, w: str(s)[:w].ljust(w)  # noqa: E731
    _fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v) if v is not None else "n/a"  # noqa: E731

    header = (
        f"\n## Evaluation Run {summary.run_id} — {summary.evaluated_at}\n\n"
        f"| Query ID        | Faithful | AnsRel | CtxPrec | CtxRec | Guard | Citations | Latency |\n"
        f"|-----------------|----------|--------|---------|--------|-------|-----------|---------|\n"
    )
    rows: list[str] = []
    for r in summary.results:
        status = "❌" if r.error else "✓"
        rows.append(
            f"| {_pad(r.query_id, 15)} "
            f"| {_pad(_fmt(r.faithfulness), 8)} "
            f"| {_pad(_fmt(r.answer_relevancy), 6)} "
            f"| {_pad(_fmt(r.context_precision), 7)} "
            f"| {_pad(_fmt(r.context_recall), 6)} "
            f"| {_pad(_fmt(r.guardrail_score), 5)} "
            f"| {_pad(r.citation_count, 9)} "
            f"| {r.latency_ms:.0f} ms |"
        )

    footer = (
        f"\n**Aggregates** — "
        f"Faithfulness: {_fmt(summary.mean_faithfulness)}  "
        f"AnsRel: {_fmt(summary.mean_answer_relevancy)}  "
        f"CtxPrec: {_fmt(summary.mean_context_precision)}  "
        f"CtxRec: {_fmt(summary.mean_context_recall)}  "
        f"Guard: {_fmt(summary.mean_guardrail_score)}  "
        f"PassRate: {_fmt(summary.guardrail_pass_rate)}  "
        f"AvgLatency: {summary.mean_latency_ms:.0f} ms  "
        f"Failed: {summary.failed_queries}/{summary.total_queries}\n"
    )

    print(header + "\n".join(rows) + footer)
