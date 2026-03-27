"""
Unit tests for kb_rag/generation/guardrails.py.

spaCy and LLM calls are mocked — no external dependencies.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.generation.guardrails import (
    FaithfulnessGuard,
    GuardrailResult,
    _FastFaithfulnessChecker,
)
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sr(content: str = "Paris is the capital of France.") -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata={},
        score=0.9,
        rank=1,
    )


def _mock_settings(
    enable_fast_check: bool = True,
    enable_llm_check: bool = True,
    faithfulness_threshold: float = 0.5,
    spacy_model: str = "en_core_web_sm",
) -> MagicMock:
    cfg = MagicMock()
    cfg.enable_fast_check = enable_fast_check
    cfg.enable_llm_check = enable_llm_check
    cfg.faithfulness_threshold = faithfulness_threshold
    cfg.spacy_model = spacy_model

    settings = MagicMock()
    settings.guardrails = cfg
    return settings


# ---------------------------------------------------------------------------
# _FastFaithfulnessChecker
# ---------------------------------------------------------------------------


class TestFastFaithfulnessChecker:
    def _make_nlp_mock(self, entities: list[tuple[str, str]], numbers: list[str]) -> MagicMock:
        """Build a minimal spaCy-like mock with given entities."""
        ent_mocks = []
        for text, label in entities:
            ent = MagicMock()
            ent.text = text
            ent.label_ = label
            ent_mocks.append(ent)

        doc = MagicMock()
        doc.ents = ent_mocks
        nlp = MagicMock(return_value=doc)
        return nlp

    def test_all_entities_in_context_returns_true(self) -> None:
        checker = _FastFaithfulnessChecker()
        nlp = self._make_nlp_mock([("Paris", "GPE")], [])
        with patch.object(_FastFaithfulnessChecker, "_get_nlp", return_value=nlp):
            context = [_sr("Paris is mentioned here.")]
            result = checker.check("Paris is the capital.", context)
        assert result is True

    def test_entity_not_in_context_returns_false(self) -> None:
        checker = _FastFaithfulnessChecker()
        nlp = self._make_nlp_mock([("Berlin", "GPE")], [])
        with patch.object(_FastFaithfulnessChecker, "_get_nlp", return_value=nlp):
            context = [_sr("Paris is the capital of France.")]
            result = checker.check("Berlin is mentioned.", context)
        assert result is False

    def test_number_not_in_context_returns_false(self) -> None:
        checker = _FastFaithfulnessChecker()
        nlp = self._make_nlp_mock([], [])  # no entities, but answer has a number
        with patch.object(_FastFaithfulnessChecker, "_get_nlp", return_value=nlp):
            context = [_sr("The year was unclear.")]
            result = checker.check("The revenue was 5000 million.", context)
        assert result is False

    def test_number_in_context_passes(self) -> None:
        checker = _FastFaithfulnessChecker()
        nlp = self._make_nlp_mock([], [])
        with patch.object(_FastFaithfulnessChecker, "_get_nlp", return_value=nlp):
            context = [_sr("The revenue was 5000 million.")]
            result = checker.check("Revenue reached 5000 million.", context)
        assert result is True

    def test_non_checked_entity_labels_ignored(self) -> None:
        """Labels like LANGUAGE, ORDINAL etc. should NOT trigger a flag."""
        checker = _FastFaithfulnessChecker()
        nlp = self._make_nlp_mock([("English", "LANGUAGE")], [])
        with patch.object(_FastFaithfulnessChecker, "_get_nlp", return_value=nlp):
            context = [_sr("Nothing relevant.")]
            result = checker.check("English is spoken there.", context)
        assert result is True  # LANGUAGE not in checked labels


# ---------------------------------------------------------------------------
# GuardrailResult defaults
# ---------------------------------------------------------------------------


class TestGuardrailResult:
    def test_default_passed_true(self) -> None:
        r = GuardrailResult(passed=True, faithfulness_score=1.0)
        assert r.passed is True
        assert r.triggered is False
        assert r.unsupported_claims == []
        assert r.fast_check_triggered is False
        assert r.llm_check_triggered is False
        assert r.disclaimer_prepended is False


# ---------------------------------------------------------------------------
# FaithfulnessGuard.check — fast check disabled
# ---------------------------------------------------------------------------


class TestFaithfulnessGuardFastCheckDisabled:
    @pytest.mark.asyncio
    async def test_skips_fast_check_when_disabled(self) -> None:
        guard = FaithfulnessGuard(llm=MagicMock())
        settings = _mock_settings(enable_fast_check=False, enable_llm_check=False)
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            answer, result = await guard.check("Answer text.", [_sr()])

        assert result.fast_check_triggered is False
        assert result.faithfulness_score == 1.0
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_answer_unchanged_when_faithful(self) -> None:
        guard = FaithfulnessGuard(llm=MagicMock())
        settings = _mock_settings(enable_fast_check=False, enable_llm_check=False)
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            answer, _ = await guard.check("Plain answer.", [_sr()])

        assert answer == "Plain answer."


# ---------------------------------------------------------------------------
# FaithfulnessGuard.check — fast check flags, LLM check runs
# ---------------------------------------------------------------------------


class TestFaithfulnessGuardLLMCheck:
    def _make_guard_with_fast_flag(self, llm_response: dict) -> FaithfulnessGuard:
        """Guard where fast check always flags (returns False) and LLM returns given dict."""
        mock_fast = MagicMock()
        mock_fast.check = MagicMock(return_value=False)

        guard = FaithfulnessGuard.__new__(FaithfulnessGuard)
        guard._fast_checker = mock_fast

        mock_llm = MagicMock()
        guard._llm = mock_llm
        guard._llm_self_check = AsyncMock(return_value=llm_response)

        return guard

    @pytest.mark.asyncio
    async def test_llm_check_triggered_when_fast_flags(self) -> None:
        guard = self._make_guard_with_fast_flag(
            {"faithful": True, "unsupported_claims": []}
        )
        settings = _mock_settings(enable_fast_check=True, enable_llm_check=True)
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            _, result = await guard.check("Answer.", [_sr()])

        assert result.fast_check_triggered is True
        assert result.llm_check_triggered is True

    @pytest.mark.asyncio
    async def test_faithful_llm_result_passes(self) -> None:
        guard = self._make_guard_with_fast_flag(
            {"faithful": True, "unsupported_claims": []}
        )
        settings = _mock_settings(
            enable_fast_check=True,
            enable_llm_check=True,
            faithfulness_threshold=0.5,
        )
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            _, result = await guard.check("Answer.", [_sr()])

        assert result.passed is True
        assert result.faithfulness_score == 1.0

    @pytest.mark.asyncio
    async def test_unsupported_claims_lower_score(self) -> None:
        guard = self._make_guard_with_fast_flag(
            {
                "faithful": False,
                "unsupported_claims": ["Claim A", "Claim B"],
            }
        )
        settings = _mock_settings(
            enable_fast_check=True,
            enable_llm_check=True,
            faithfulness_threshold=0.5,
        )
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            # Answer with ~4 sentences → 2/4 unsupported → score = 0.5
            _, result = await guard.check(
                "Sentence one. Sentence two. Sentence three. Sentence four.",
                [_sr()],
            )

        assert result.unsupported_claims == ["Claim A", "Claim B"]
        assert result.faithfulness_score < 1.0

    @pytest.mark.asyncio
    async def test_disclaimer_prepended_when_below_threshold(self) -> None:
        guard = self._make_guard_with_fast_flag(
            {
                "faithful": False,
                "unsupported_claims": ["Bad claim 1", "Bad claim 2", "Bad claim 3"],
            }
        )
        settings = _mock_settings(
            enable_fast_check=True,
            enable_llm_check=True,
            faithfulness_threshold=0.9,  # very strict threshold
        )
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            answer, result = await guard.check("One sentence.", [_sr()])

        assert result.disclaimer_prepended is True
        assert "Faithfulness warning" in answer
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_no_disclaimer_when_above_threshold(self) -> None:
        guard = self._make_guard_with_fast_flag(
            {"faithful": True, "unsupported_claims": []}
        )
        settings = _mock_settings(
            enable_fast_check=True,
            enable_llm_check=True,
            faithfulness_threshold=0.5,
        )
        with patch("kb_rag.generation.guardrails.get_settings", return_value=settings):
            answer, result = await guard.check("Good answer.", [_sr()])

        assert result.disclaimer_prepended is False
        assert "Faithfulness warning" not in answer


# ---------------------------------------------------------------------------
# FaithfulnessGuard._llm_self_check
# ---------------------------------------------------------------------------


class TestLLMSelfCheck:
    @pytest.mark.asyncio
    async def test_valid_json_response_parsed(self) -> None:
        mock_llm = AsyncMock()
        response = MagicMock()
        response.text = '{"faithful": false, "unsupported_claims": ["Claim X"]}'
        mock_llm.acomplete = AsyncMock(return_value=response)

        guard = FaithfulnessGuard(llm=mock_llm)
        result = await guard._llm_self_check("Answer.", [_sr()])

        assert result["faithful"] is False
        assert result["unsupported_claims"] == ["Claim X"]

    @pytest.mark.asyncio
    async def test_json_embedded_in_text_extracted(self) -> None:
        mock_llm = AsyncMock()
        response = MagicMock()
        response.text = (
            'Here is the result:\n{"faithful": true, "unsupported_claims": []}\nEnd.'
        )
        mock_llm.acomplete = AsyncMock(return_value=response)

        guard = FaithfulnessGuard(llm=mock_llm)
        result = await guard._llm_self_check("Answer.", [_sr()])

        assert result["faithful"] is True

    @pytest.mark.asyncio
    async def test_invalid_json_fails_open(self) -> None:
        mock_llm = AsyncMock()
        response = MagicMock()
        response.text = "This is not JSON at all."
        mock_llm.acomplete = AsyncMock(return_value=response)

        guard = FaithfulnessGuard(llm=mock_llm)
        result = await guard._llm_self_check("Answer.", [_sr()])

        # Fail-open: treat as faithful
        assert result["faithful"] is True
        assert result["unsupported_claims"] == []

    @pytest.mark.asyncio
    async def test_llm_exception_fails_open(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.acomplete = AsyncMock(side_effect=RuntimeError("LLM down"))

        guard = FaithfulnessGuard(llm=mock_llm)
        result = await guard._llm_self_check("Answer.", [_sr()])

        assert result["faithful"] is True
        assert result["unsupported_claims"] == []
