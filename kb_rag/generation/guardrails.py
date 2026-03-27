"""
Faithfulness guardrails for kb-rag.

Detects and flags answers that introduce facts not supported by the retrieved
context. Runs a two-stage check to balance speed and accuracy:

Stage 1 — Fast check (regex + NER)
    Extracts named entities and numeric values from the answer using spaCy.
    If any entity or number cannot be found in any context passage, the
    answer is flagged as potentially unfaithful. This stage adds ~5 ms.

Stage 2 — LLM self-check (only when fast check flags the answer)
    Asks the same LLM to evaluate its own answer against the context.
    The LLM responds with structured JSON:
        {"faithful": bool, "unsupported_claims": ["claim 1", ...]}
    This stage adds ~200–400 ms but is only triggered for flagged responses.

Final score
    A float in [0.0, 1.0] derived from the LLM self-check output:
    • 1.0  = fully faithful (no unsupported claims)
    • 0.0  = completely unfaithful
    • Intermediate values based on the ratio of unsupported sentences.

If faithfulness_score < config threshold:
    • A disclaimer is prepended to the answer.
    • ``unsupported_claims`` are included in the GuardrailResult.
    • The full response is logged for audit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from kb_rag.config import get_settings
from kb_rag.storage.vector_store import SearchResult

logger = structlog.get_logger(__name__)

_DISCLAIMER = (
    "⚠️ **Faithfulness warning**: Parts of this answer could not be fully "
    "verified against the provided sources. Please review the citations carefully.\n\n"
)

_SELF_CHECK_PROMPT = """\
You are a strict fact-checker. Below is a QUESTION, a set of CONTEXT passages, \
and an ANSWER.

Your task: Identify every factual claim in the ANSWER that is NOT directly \
supported by the CONTEXT passages. A claim is "unsupported" if it introduces \
facts, numbers, names, or events not mentioned in the context.

Respond with ONLY valid JSON in this exact format:
{{
  "faithful": <true if all claims are supported, false otherwise>,
  "unsupported_claims": ["<claim 1>", "<claim 2>"]
}}

--- CONTEXT ---
{context}
--- END CONTEXT ---

QUESTION: {question}

ANSWER: {answer}

JSON response:"""


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class GuardrailResult:
    """Result of the faithfulness check.

    Attributes:
        passed: True if the answer meets the faithfulness threshold.
        faithfulness_score: Float in [0.0, 1.0]. Higher = more faithful.
        triggered: True if any guardrail stage flagged the answer.
        unsupported_claims: List of specific unsupported claims identified
                            by the LLM self-check (empty if fast-check passed).
        fast_check_triggered: True if the regex/NER stage flagged the answer.
        llm_check_triggered: True if the LLM self-check was run.
        disclaimer_prepended: True if a disclaimer was added to the answer.
    """

    passed: bool
    faithfulness_score: float
    triggered: bool = False
    unsupported_claims: list[str] = field(default_factory=list)
    fast_check_triggered: bool = False
    llm_check_triggered: bool = False
    disclaimer_prepended: bool = False


# ---------------------------------------------------------------------------
# Fast NER-based check
# ---------------------------------------------------------------------------


class _FastFaithfulnessChecker:
    """Regex + spaCy NER check for obvious hallucinations.

    Flags an answer when it contains named entities or numbers not found
    (case-insensitively) in any of the context passages.
    """

    _nlp: Any = None  # Lazy-loaded spaCy model

    @classmethod
    def _get_nlp(cls) -> Any:
        """Lazily load the spaCy pipeline.

        Returns:
            spacy.Language: Loaded NLP pipeline.
        """
        if cls._nlp is None:
            import spacy  # type: ignore[import]

            model = get_settings().guardrails.spacy_model
            try:
                cls._nlp = spacy.load(model)
            except OSError:
                import subprocess  # noqa: S404
                import sys

                subprocess.run(  # noqa: S603
                    [sys.executable, "-m", "spacy", "download", model], check=True
                )
                cls._nlp = spacy.load(model)
        return cls._nlp

    def check(self, answer: str, context_nodes: list[SearchResult]) -> bool:
        """Return True if the answer appears faithful (no suspicious entities).

        Args:
            answer: Generated answer text.
            context_nodes: Retrieved context chunks.

        Returns:
            bool: False if suspicious entities were found (answer flagged).
        """
        context_text = " ".join(n.content for n in context_nodes).lower()

        nlp = self._get_nlp()
        doc = nlp(answer)

        suspicious: list[str] = []

        # Check named entities (PERSON, ORG, GPE, DATE, MONEY, etc.)
        for ent in doc.ents:
            if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART"}:
                if ent.text.lower() not in context_text:
                    suspicious.append(f"entity:{ent.text}")

        # Check numeric values (cardinal numbers, percentages, money)
        number_pattern = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s?%|k|m|bn)?\b")
        answer_numbers = number_pattern.findall(answer.lower())
        for num in answer_numbers:
            if num not in context_text:
                suspicious.append(f"number:{num}")

        if suspicious:
            logger.debug(
                "fast_check_suspicious_content",
                suspicious_items=suspicious[:10],
            )
            return False  # Flagged — run LLM self-check

        return True  # Appears faithful


# ---------------------------------------------------------------------------
# FaithfulnessGuard
# ---------------------------------------------------------------------------


class FaithfulnessGuard:
    """Two-stage faithfulness checker for generated answers.

    Args:
        llm: LlamaIndex LLM instance. If None, the generator's LLM is used.
    """

    def __init__(self, llm: Any | None = None) -> None:
        self._llm = llm
        self._fast_checker = _FastFaithfulnessChecker()

    def _get_llm(self) -> Any:
        """Return or initialise the LLM for self-check.

        Returns:
            LlamaIndex LLM adapter.
        """
        if self._llm is None:
            from kb_rag.config import LLMProvider
            from kb_rag.generation.generator import _build_llm

            settings = get_settings()
            self._llm = _build_llm(settings.llm.provider, settings)
        return self._llm

    async def check(
        self,
        answer: str,
        context_nodes: list[SearchResult],
    ) -> tuple[str, GuardrailResult]:
        """Run faithfulness checks and optionally add a disclaimer.

        Args:
            answer: The LLM-generated answer text.
            context_nodes: The context chunks passed to the generator.

        Returns:
            tuple[str, GuardrailResult]:
                - The (possibly disclaimer-prepended) answer string.
                - The structured guardrail result.
        """
        settings = get_settings()
        cfg = settings.guardrails

        result = GuardrailResult(passed=True, faithfulness_score=1.0)

        # ── Stage 1: Fast check ────────────────────────────────────────
        if cfg.enable_fast_check:
            fast_ok = self._fast_checker.check(answer, context_nodes)
            if not fast_ok:
                result.fast_check_triggered = True
                result.triggered = True
                logger.info("guardrail_fast_check_triggered")

        # ── Stage 2: LLM self-check (only if fast check flagged) ───────
        if result.fast_check_triggered and cfg.enable_llm_check:
            result.llm_check_triggered = True
            llm_result = await self._llm_self_check(answer, context_nodes)
            result.unsupported_claims = llm_result.get("unsupported_claims", [])

            n_claims = max(len(result.unsupported_claims), 1)
            n_sentences = max(len(re.split(r"[.!?]", answer)), 1)
            result.faithfulness_score = max(
                0.0, 1.0 - len(result.unsupported_claims) / n_sentences
            )
            result.passed = llm_result.get("faithful", True)

            logger.info(
                "guardrail_llm_check_complete",
                faithful=result.passed,
                unsupported_count=len(result.unsupported_claims),
                faithfulness_score=result.faithfulness_score,
            )
        elif not result.triggered:
            result.faithfulness_score = 1.0
            result.passed = True

        # ── Apply threshold ────────────────────────────────────────────
        if result.faithfulness_score < cfg.faithfulness_threshold:
            result.passed = False
            result.disclaimer_prepended = True
            answer = _DISCLAIMER + answer

            logger.warning(
                "guardrail_threshold_breached",
                faithfulness_score=result.faithfulness_score,
                threshold=cfg.faithfulness_threshold,
                unsupported_claims=result.unsupported_claims,
                answer_preview=answer[:200],
            )

        return answer, result

    async def _llm_self_check(
        self,
        answer: str,
        context_nodes: list[SearchResult],
    ) -> dict[str, Any]:
        """Ask the LLM to verify its own answer against the context.

        Args:
            answer: Generated answer to verify.
            context_nodes: Context passages used for generation.

        Returns:
            dict: Parsed JSON response with ``faithful`` and
                  ``unsupported_claims`` keys.
        """
        context_text = "\n\n".join(
            f"[SOURCE_{i+1}] {n.content}" for i, n in enumerate(context_nodes)
        )
        prompt = _SELF_CHECK_PROMPT.format(
            context=context_text,
            question="(see answer)",
            answer=answer,
        )

        llm = self._get_llm()
        try:
            response = await llm.acomplete(prompt)
            raw = response.text.strip()

            # Extract JSON even if the model adds surrounding text
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                parsed: dict[str, Any] = json.loads(json_match.group())
                if "faithful" in parsed:
                    return parsed
        except (ValueError, json.JSONDecodeError, RuntimeError, OSError) as exc:
            logger.warning("guardrail_llm_check_failed", error=str(exc))

        # Default: treat as faithful if self-check fails (fail-open)
        return {"faithful": True, "unsupported_claims": []}
