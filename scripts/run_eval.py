"""
CLI runner for the kb-rag evaluation suite.

Usage
-----
    # Run all queries (requires a running knowledge base)
    python scripts/run_eval.py

    # Run only factual queries
    python scripts/run_eval.py --category factual

    # Run the first N queries
    python scripts/run_eval.py --limit 5

    # Skip RAGAS scoring (faster — only kb-rag guardrail metrics)
    python scripts/run_eval.py --no-ragas

    # Use higher concurrency
    python scripts/run_eval.py --concurrency 5

    # Run a specific query by ID
    python scripts/run_eval.py --query-id factual_001

    # Assert thresholds (exit code 1 if any threshold is breached)
    python scripts/run_eval.py --min-faithfulness 0.8 --min-answer-relevancy 0.7

Exit codes
----------
    0 — all queries completed and all thresholds met (or no thresholds set)
    1 — one or more threshold assertions failed
    2 — pipeline error (cannot connect to database, etc.)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure the project root is on PYTHONPATH when running the script directly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed argument values.
    """
    parser = argparse.ArgumentParser(
        description="Run the kb-rag evaluation suite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Query selection
    selection = parser.add_argument_group("query selection")
    selection.add_argument(
        "--category",
        choices=["factual", "multi_hop", "numerical", "negative", "edge_case", "summarisation"],
        default=None,
        help="Run only queries in this category",
    )
    selection.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default=None,
        help="Run only queries of this difficulty",
    )
    selection.add_argument(
        "--query-id",
        default=None,
        metavar="ID",
        help="Run a single query by its stable identifier",
    )
    selection.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Cap the number of queries to run",
    )

    # Execution options
    execution = parser.add_argument_group("execution")
    execution.add_argument(
        "--concurrency",
        type=int,
        default=3,
        metavar="N",
        help="Maximum concurrent queries (default: 3)",
    )
    execution.add_argument(
        "--no-ragas",
        action="store_true",
        help="Skip RAGAS scoring (only kb-rag guardrail metrics are computed)",
    )
    execution.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write results JSON to eval/results/",
    )

    # Threshold assertions (for CI)
    thresholds = parser.add_argument_group("threshold assertions (for CI)")
    thresholds.add_argument(
        "--min-faithfulness",
        type=float,
        default=None,
        metavar="F",
        help="Fail if mean RAGAS faithfulness < F",
    )
    thresholds.add_argument(
        "--min-answer-relevancy",
        type=float,
        default=None,
        metavar="F",
        help="Fail if mean RAGAS answer relevancy < F",
    )
    thresholds.add_argument(
        "--min-context-precision",
        type=float,
        default=None,
        metavar="F",
        help="Fail if mean RAGAS context precision < F",
    )
    thresholds.add_argument(
        "--min-context-recall",
        type=float,
        default=None,
        metavar="F",
        help="Fail if mean RAGAS context recall < F",
    )
    thresholds.add_argument(
        "--min-guardrail-pass-rate",
        type=float,
        default=None,
        metavar="F",
        help="Fail if guardrail pass rate < F",
    )

    return parser.parse_args()


def _select_queries(args: argparse.Namespace):  # type: ignore[return]
    """Apply CLI filters to the EVAL_QUERIES dataset.

    Args:
        args: Parsed CLI arguments.

    Returns:
        list[EvalQuery]: Filtered list of queries to run.
    """
    from kb_rag.eval.test_queries import (
        EVAL_QUERIES,
        Difficulty,
        QueryCategory,
        get_queries_by_category,
        get_queries_by_difficulty,
        get_query_by_id,
    )

    if args.query_id:
        q = get_query_by_id(args.query_id)
        if q is None:
            print(f"[error] Unknown query ID '{args.query_id}'.", file=sys.stderr)
            sys.exit(2)
        return [q]

    queries = list(EVAL_QUERIES)

    if args.category:
        cat = QueryCategory(args.category)
        queries = [q for q in queries if q.category == cat]

    if args.difficulty:
        diff = Difficulty(args.difficulty)
        queries = [q for q in queries if q.difficulty == diff]

    if args.limit:
        queries = queries[: args.limit]

    if not queries:
        print("[error] No queries match the given filters.", file=sys.stderr)
        sys.exit(2)

    return queries


def _check_thresholds(summary: Any, args: argparse.Namespace) -> bool:  # type: ignore[name-defined]
    """Assert metric thresholds; print failures.

    Args:
        summary: Completed EvalSummary.
        args: Parsed CLI arguments carrying threshold flags.

    Returns:
        bool: True if all thresholds are met.
    """
    checks = [
        ("faithfulness", args.min_faithfulness, summary.mean_faithfulness),
        ("answer_relevancy", args.min_answer_relevancy, summary.mean_answer_relevancy),
        ("context_precision", args.min_context_precision, summary.mean_context_precision),
        ("context_recall", args.min_context_recall, summary.mean_context_recall),
        ("guardrail_pass_rate", args.min_guardrail_pass_rate, summary.guardrail_pass_rate),
    ]

    all_passed = True
    for name, threshold, actual in checks:
        if threshold is None:
            continue
        if actual is None:
            print(
                f"[threshold] {name}: SKIP (metric not computed — install ragas?)",
                file=sys.stderr,
            )
            continue
        if actual < threshold:
            print(
                f"[threshold] FAIL {name}: {actual:.4f} < {threshold:.4f}",
                file=sys.stderr,
            )
            all_passed = False
        else:
            print(f"[threshold] PASS {name}: {actual:.4f} >= {threshold:.4f}")

    return all_passed


async def _main(args: argparse.Namespace) -> int:
    """Async entry point.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Process exit code (0 = success, 1 = threshold failure, 2 = error).
    """
    from kb_rag.eval.ragas_eval import run_evaluation

    queries = _select_queries(args)

    print(f"[eval] Running {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}…")

    try:
        summary = await run_evaluation(
            queries,
            run_ragas=not args.no_ragas,
            save_results=not args.no_save,
            concurrency=args.concurrency,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Evaluation pipeline failed: {exc}", file=sys.stderr)
        return 2

    if _check_thresholds(summary, args):
        return 0
    return 1


def main() -> None:
    """Synchronous CLI entry point."""
    args = _parse_args()
    exit_code = asyncio.run(_main(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
