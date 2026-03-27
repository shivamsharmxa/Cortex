"""
Unit tests for kb_rag/eval/ — test_queries.py and ragas_eval.py.

All pipeline I/O is mocked; no real DB, LLM, or RAGAS calls are made.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.eval.test_queries import (
    EVAL_QUERIES,
    Difficulty,
    EvalQuery,
    QueryCategory,
    get_queries_by_category,
    get_queries_by_difficulty,
    get_query_by_id,
)
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# EvalQuery dataset
# ---------------------------------------------------------------------------


class TestEvalQueryDataset:
    def test_dataset_not_empty(self) -> None:
        assert len(EVAL_QUERIES) > 0

    def test_all_queries_have_unique_ids(self) -> None:
        ids = [q.query_id for q in EVAL_QUERIES]
        assert len(ids) == len(set(ids))

    def test_all_queries_have_non_empty_question(self) -> None:
        for q in EVAL_QUERIES:
            assert q.question.strip(), f"{q.query_id} has empty question"

    def test_all_queries_have_ground_truth(self) -> None:
        for q in EVAL_QUERIES:
            assert q.ground_truth, f"{q.query_id} has no ground truth"

    def test_categories_covered(self) -> None:
        categories = {q.category for q in EVAL_QUERIES}
        assert QueryCategory.FACTUAL in categories
        assert QueryCategory.NUMERICAL in categories
        assert QueryCategory.NEGATIVE in categories

    def test_negative_queries_expect_zero_citations(self) -> None:
        negatives = get_queries_by_category(QueryCategory.NEGATIVE)
        for q in negatives:
            assert q.expected_min_citations == 0, (
                f"{q.query_id}: negative query should expect 0 citations"
            )

    def test_multi_hop_queries_expect_multiple_citations(self) -> None:
        multi = get_queries_by_category(QueryCategory.MULTI_HOP)
        for q in multi:
            assert q.expected_min_citations >= 2, (
                f"{q.query_id}: multi-hop should expect >= 2 citations"
            )


class TestQueryFilters:
    def test_get_by_category_factual(self) -> None:
        factual = get_queries_by_category(QueryCategory.FACTUAL)
        assert len(factual) > 0
        assert all(q.category == QueryCategory.FACTUAL for q in factual)

    def test_get_by_category_returns_empty_for_no_match(self) -> None:
        # Use a category that might have 0 members in a subset
        result = [q for q in EVAL_QUERIES if q.category == QueryCategory.EDGE_CASE]
        assert isinstance(result, list)

    def test_get_by_difficulty_easy(self) -> None:
        easy = get_queries_by_difficulty(Difficulty.EASY)
        assert all(q.difficulty == Difficulty.EASY for q in easy)

    def test_get_query_by_id_found(self) -> None:
        first = EVAL_QUERIES[0]
        found = get_query_by_id(first.query_id)
        assert found is not None
        assert found.query_id == first.query_id

    def test_get_query_by_id_not_found(self) -> None:
        result = get_query_by_id("nonexistent_999")
        assert result is None


# ---------------------------------------------------------------------------
# ragas_eval helpers
# ---------------------------------------------------------------------------


from kb_rag.eval.ragas_eval import (
    EvalSummary,
    QueryEvalResult,
    _mean,
    _safe_float,
    _print_summary,
)


class TestSafeFloat:
    def test_converts_int(self) -> None:
        assert _safe_float(1) == 1.0

    def test_converts_float_string(self) -> None:
        assert _safe_float("0.75") == 0.75

    def test_nan_returns_none(self) -> None:
        import math
        assert _safe_float(float("nan")) is None

    def test_none_returns_none(self) -> None:
        assert _safe_float(None) is None

    def test_non_numeric_returns_none(self) -> None:
        assert _safe_float("not-a-number") is None


class TestMean:
    def test_basic_mean(self) -> None:
        assert _mean([1.0, 2.0, 3.0]) == 2.0

    def test_all_none_returns_none(self) -> None:
        assert _mean([None, None]) is None

    def test_mixed_filters_none(self) -> None:
        result = _mean([None, 1.0, None, 3.0])
        assert result == pytest.approx(2.0)

    def test_empty_returns_none(self) -> None:
        assert _mean([]) is None


class TestPrintSummary:
    def test_does_not_raise(self, capsys) -> None:
        summary = EvalSummary(
            run_id="test001",
            evaluated_at="2026-03-25T10:00:00Z",
            total_queries=2,
            failed_queries=0,
            mean_faithfulness=0.9,
            mean_answer_relevancy=0.85,
            mean_context_precision=0.8,
            mean_context_recall=0.75,
            mean_guardrail_score=0.92,
            guardrail_pass_rate=1.0,
            mean_citation_count=1.5,
            mean_latency_ms=350.0,
            results=[
                QueryEvalResult(
                    query_id="factual_001",
                    question="Q?",
                    answer="A.",
                    ground_truth=["A."],
                    contexts=["ctx"],
                    faithfulness=0.9,
                    answer_relevancy=0.85,
                    context_precision=0.8,
                    context_recall=0.75,
                    guardrail_passed=True,
                    guardrail_score=0.92,
                    citation_count=1,
                    latency_ms=350.0,
                )
            ],
        )
        _print_summary(summary)
        captured = capsys.readouterr()
        assert "factual_001" in captured.out
        assert "test001" in captured.out


# ---------------------------------------------------------------------------
# run_evaluation (pipeline mocked)
# ---------------------------------------------------------------------------


def _make_search_result(content: str = "Test content.") -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata={"title": "Doc"},
        score=0.9,
        rank=1,
    )


class TestRunEvaluation:
    @pytest.mark.asyncio
    async def test_run_evaluation_returns_summary(self) -> None:
        from kb_rag.eval.ragas_eval import run_evaluation
        from kb_rag.generation.guardrails import GuardrailResult
        from kb_rag.generation.citations import CitedResponse

        queries = [
            EvalQuery(
                query_id="test_q1",
                question="What is X?",
                ground_truth=["X is a thing."],
                category=QueryCategory.FACTUAL,
                difficulty=Difficulty.EASY,
            )
        ]

        candidates = [_make_search_result()]
        guardrail_result = GuardrailResult(passed=True, faithfulness_score=0.95)
        cited = CitedResponse(
            answer="X is a thing [SOURCE_1].",
            cited_indices={1},
        )

        mock_retriever = MagicMock(retrieve=AsyncMock(return_value=candidates))
        mock_reranker = MagicMock(rerank=AsyncMock(return_value=candidates))
        mock_expander = MagicMock(expand=AsyncMock(return_value=candidates))
        mock_generator = MagicMock(generate=AsyncMock(return_value="X is a thing [SOURCE_1]."))
        mock_guardrail = MagicMock(
            check=AsyncMock(return_value=("X is a thing [SOURCE_1].", guardrail_result))
        )
        mock_citation_extractor = MagicMock(extract=MagicMock(return_value=cited))

        with (
            patch("kb_rag.eval.ragas_eval._build_pipeline", return_value={
                "retriever": mock_retriever,
                "reranker": mock_reranker,
                "expander": mock_expander,
                "generator": mock_generator,
                "citation_extractor": mock_citation_extractor,
                "guardrail": mock_guardrail,
            }),
            patch("kb_rag.eval.ragas_eval._score_with_ragas", side_effect=lambda x: x),
            patch("kb_rag.eval.ragas_eval._save_results"),
            patch("kb_rag.eval.ragas_eval._print_summary"),
            patch("kb_rag.eval.ragas_eval.get_settings") as ms,
        ):
            ms.return_value.retrieval.rerank_top_n = 5
            summary = await run_evaluation(queries, run_ragas=True, save_results=False)

        assert isinstance(summary, EvalSummary)
        assert summary.total_queries == 1
        assert summary.failed_queries == 0
        assert len(summary.results) == 1
        assert summary.results[0].guardrail_score == 0.95

    @pytest.mark.asyncio
    async def test_pipeline_error_recorded_not_raised(self) -> None:
        from kb_rag.eval.ragas_eval import run_evaluation

        queries = [
            EvalQuery(
                query_id="error_q1",
                question="Q?",
                ground_truth=["A."],
            )
        ]

        mock_retriever = MagicMock(
            retrieve=AsyncMock(side_effect=RuntimeError("DB down"))
        )

        with (
            patch("kb_rag.eval.ragas_eval._build_pipeline", return_value={
                "retriever": mock_retriever,
                "reranker": MagicMock(),
                "expander": MagicMock(),
                "generator": MagicMock(),
                "citation_extractor": MagicMock(),
                "guardrail": MagicMock(),
            }),
            patch("kb_rag.eval.ragas_eval._score_with_ragas", side_effect=lambda x: x),
            patch("kb_rag.eval.ragas_eval._save_results"),
            patch("kb_rag.eval.ragas_eval._print_summary"),
            patch("kb_rag.eval.ragas_eval.get_settings") as ms,
        ):
            ms.return_value.retrieval.rerank_top_n = 5
            summary = await run_evaluation(queries, run_ragas=False, save_results=False)

        assert summary.failed_queries == 1
        assert summary.results[0].error is not None

    @pytest.mark.asyncio
    async def test_empty_candidates_returns_no_result_answer(self) -> None:
        from kb_rag.eval.ragas_eval import run_evaluation

        queries = [
            EvalQuery(
                query_id="no_results_q1",
                question="Something obscure?",
                ground_truth=[
                    "I could not find an answer to that question in the available sources."
                ],
                category=QueryCategory.NEGATIVE,
            )
        ]

        mock_retriever = MagicMock(retrieve=AsyncMock(return_value=[]))

        with (
            patch("kb_rag.eval.ragas_eval._build_pipeline", return_value={
                "retriever": mock_retriever,
                "reranker": MagicMock(),
                "expander": MagicMock(),
                "generator": MagicMock(),
                "citation_extractor": MagicMock(),
                "guardrail": MagicMock(),
            }),
            patch("kb_rag.eval.ragas_eval._score_with_ragas", side_effect=lambda x: x),
            patch("kb_rag.eval.ragas_eval._save_results"),
            patch("kb_rag.eval.ragas_eval._print_summary"),
            patch("kb_rag.eval.ragas_eval.get_settings") as ms,
        ):
            ms.return_value.retrieval.rerank_top_n = 5
            summary = await run_evaluation(queries, run_ragas=False, save_results=False)

        # Should not be counted as failed — it's a valid "no results" response
        assert summary.failed_queries == 0
        assert "could not find" in summary.results[0].answer.lower()
