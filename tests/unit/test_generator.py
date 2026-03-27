"""
Unit tests for kb_rag/generation/generator.py.

LLM is mocked — no real API calls.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kb_rag.generation.generator import (
    GenerationError,
    RAGGenerator,
    _build_llm,
    build_prompt,
)
from kb_rag.storage.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sr(content: str = "Context text.", score: float = 0.9) -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        metadata={"title": "Test Doc"},
        score=score,
        rank=1,
    )


def _mock_llm_response(text: str) -> MagicMock:
    resp = MagicMock()
    resp.text = text
    return resp


# ---------------------------------------------------------------------------
# build_prompt
# ---------------------------------------------------------------------------


class TestBuildPrompt:
    def test_contains_query(self) -> None:
        nodes = [_sr("Some context.")]
        prompt = build_prompt("What is X?", nodes)
        assert "What is X?" in prompt

    def test_source_markers_present(self) -> None:
        nodes = [_sr("First."), _sr("Second.")]
        prompt = build_prompt("Q?", nodes)
        assert "[SOURCE_1]" in prompt
        assert "[SOURCE_2]" in prompt

    def test_content_in_prompt(self) -> None:
        nodes = [_sr("Unique content XYZ.")]
        prompt = build_prompt("Q?", nodes)
        assert "Unique content XYZ." in prompt

    def test_context_block_delimiters(self) -> None:
        nodes = [_sr()]
        prompt = build_prompt("Q?", nodes)
        assert "--- CONTEXT ---" in prompt
        assert "--- END CONTEXT ---" in prompt

    def test_empty_context(self) -> None:
        prompt = build_prompt("Q?", [])
        assert "Question: Q?" in prompt
        assert "[SOURCE_" not in prompt


# ---------------------------------------------------------------------------
# _build_llm
# ---------------------------------------------------------------------------


class TestBuildLlm:
    def test_anthropic_provider(self) -> None:
        from kb_rag.config import LLMProvider

        settings = MagicMock()
        settings.llm.model = "claude-sonnet-4-6"
        settings.llm.anthropic_api_key = "sk-ant-test"
        settings.llm.max_tokens = 1024
        settings.llm.temperature = 0.1

        with patch("kb_rag.generation.generator.LLMProvider", LLMProvider):
            with patch("llama_index.llms.anthropic.Anthropic") as mock_cls:
                mock_cls.return_value = MagicMock()
                result = _build_llm(LLMProvider.ANTHROPIC, settings)
                mock_cls.assert_called_once()

    def test_unknown_provider_raises(self) -> None:
        settings = MagicMock()
        with pytest.raises(GenerationError, match="Unknown LLM provider"):
            _build_llm("totally_unknown_provider", settings)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# RAGGenerator._complete
# ---------------------------------------------------------------------------


class TestRAGGeneratorComplete:
    @pytest.mark.asyncio
    async def test_returns_answer_text(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.acomplete = AsyncMock(return_value=_mock_llm_response("The answer is 42."))

        gen = RAGGenerator(llm=mock_llm)
        answer = await gen.generate("What is the answer?", [_sr()])

        assert answer == "The answer is 42."

    @pytest.mark.asyncio
    async def test_llm_called_once(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.acomplete = AsyncMock(return_value=_mock_llm_response("Answer."))

        gen = RAGGenerator(llm=mock_llm)
        await gen.generate("Q?", [_sr()])

        mock_llm.acomplete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_runtime_error_raises_generation_error(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.acomplete = AsyncMock(side_effect=RuntimeError("API down"))

        gen = RAGGenerator(llm=mock_llm)
        with pytest.raises(GenerationError, match="LLM completion failed"):
            await gen.generate("Q?", [_sr()])

    @pytest.mark.asyncio
    async def test_os_error_raises_generation_error(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.acomplete = AsyncMock(side_effect=OSError("connection refused"))

        gen = RAGGenerator(llm=mock_llm)
        with pytest.raises(GenerationError):
            await gen.generate("Q?", [_sr()])


# ---------------------------------------------------------------------------
# RAGGenerator._stream
# ---------------------------------------------------------------------------


class TestRAGGeneratorStream:
    @pytest.mark.asyncio
    async def test_stream_yields_tokens(self) -> None:
        tokens = ["Hello", " ", "world", "!"]

        async def _fake_stream(_prompt: str):
            for t in tokens:
                chunk = MagicMock()
                chunk.delta = t
                yield chunk

        mock_llm = MagicMock()
        mock_llm.astream_complete = _fake_stream

        gen = RAGGenerator(llm=mock_llm)
        gen_result = await gen.generate("Q?", [_sr()], stream=True)

        collected: list[str] = []
        async for token in gen_result:
            collected.append(token)

        assert collected == tokens

    @pytest.mark.asyncio
    async def test_stream_skips_empty_deltas(self) -> None:
        async def _fake_stream(_prompt: str):
            for t in ["A", "", "B", None]:
                chunk = MagicMock()
                chunk.delta = t
                yield chunk

        mock_llm = MagicMock()
        mock_llm.astream_complete = _fake_stream

        gen = RAGGenerator(llm=mock_llm)
        gen_result = await gen.generate("Q?", [_sr()], stream=True)

        collected: list[str] = []
        async for token in gen_result:
            collected.append(token)

        # Empty string and None should be excluded
        assert "" not in collected
        assert None not in collected  # type: ignore[comparison-overlap]

    @pytest.mark.asyncio
    async def test_stream_error_raises_generation_error(self) -> None:
        async def _failing_stream(_prompt: str):
            raise RuntimeError("stream broken")
            yield  # make it a generator

        mock_llm = MagicMock()
        mock_llm.astream_complete = _failing_stream

        gen = RAGGenerator(llm=mock_llm)
        gen_result = await gen.generate("Q?", [_sr()], stream=True)

        with pytest.raises(GenerationError, match="LLM stream failed"):
            async for _ in gen_result:
                pass
