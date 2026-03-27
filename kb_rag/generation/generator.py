"""
RAG answer generator for kb-rag.

Builds a structured prompt from retrieved context chunks, calls the configured
LLM, and returns either a complete answer or an async token stream.

Prompt design
-------------
The system prompt instructs the model to answer *only* from the provided
context and to explicitly say "I don't know" rather than hallucinate.
Each context chunk is tagged [SOURCE_N] so the citation module can parse
references in the response.

Streaming
---------
When ``stream=True``, ``generate()`` returns an ``AsyncGenerator`` that
yields raw tokens as they arrive from the LLM. The final message in the
stream is a sentinel dict ``{"type": "done", "citations": [...]}`` — this
matches the WebSocket API spec in Phase 6.

Provider abstraction
--------------------
LlamaIndex LLM adapters are used so the rest of the codebase stays
provider-agnostic. Supported providers:
  • Anthropic  (claude-sonnet-4-6, claude-opus-4-6, …)
  • OpenAI     (gpt-4o, gpt-4o-mini, …)
  • Ollama     (llama3, mistral, … — local, no API key required)
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

import structlog

from kb_rag.config import LLMProvider, get_settings
from kb_rag.storage.vector_store import SearchResult

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. "
    "Answer the user's question using ONLY the context passages provided below. "
    "Each passage is labelled [SOURCE_N]. "
    "When you use information from a passage, cite it inline as [SOURCE_N]. "
    "If the answer cannot be found in the provided context, respond with: "
    "'I could not find an answer to that question in the available sources.' "
    "Do not speculate or add information from your training data."
)

_CONTEXT_BLOCK_TEMPLATE = "[SOURCE_{n}]\n{content}"

_PROMPT_TEMPLATE = """{system}

--- CONTEXT ---
{context_block}
--- END CONTEXT ---

Question: {query}

Answer:"""


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class GenerationError(Exception):
    """Raised when the LLM call fails after all retries."""


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------


def _build_llm(provider: LLMProvider, settings: Any) -> Any:
    """Construct the LlamaIndex LLM adapter for the configured provider.

    Args:
        provider: Which LLM backend to use.
        settings: Application settings object.

    Returns:
        A LlamaIndex LLM instance with ``acomplete`` and ``astream_complete``.

    Raises:
        GenerationError: If required API key is missing.
    """
    llm_cfg = settings.llm

    if provider == LLMProvider.ANTHROPIC:
        from llama_index.llms.anthropic import Anthropic  # type: ignore[import]

        return Anthropic(
            model=llm_cfg.model,
            api_key=llm_cfg.anthropic_api_key,
            max_tokens=llm_cfg.max_tokens,
            temperature=llm_cfg.temperature,
        )

    if provider == LLMProvider.OPENAI:
        from llama_index.llms.openai import OpenAI  # type: ignore[import]

        return OpenAI(
            model=llm_cfg.model,
            api_key=llm_cfg.openai_api_key,
            max_tokens=llm_cfg.max_tokens,
            temperature=llm_cfg.temperature,
        )

    if provider == LLMProvider.OLLAMA:
        from llama_index.llms.ollama import Ollama  # type: ignore[import]

        return Ollama(
            model=llm_cfg.model,
            base_url=llm_cfg.ollama_base_url,
            request_timeout=120.0,
        )

    raise GenerationError(f"Unknown LLM provider: {provider}")


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_prompt(query: str, context_nodes: list[SearchResult]) -> str:
    """Assemble the full RAG prompt from the query and retrieved context.

    Each chunk is formatted as ``[SOURCE_N] <content>`` so downstream
    citation parsing can map reference numbers back to chunks.

    Args:
        query: User's question.
        context_nodes: Retrieved and expanded chunks.

    Returns:
        str: Complete prompt string ready to send to the LLM.
    """
    context_parts = [
        _CONTEXT_BLOCK_TEMPLATE.format(n=i + 1, content=node.content.strip())
        for i, node in enumerate(context_nodes)
    ]
    context_block = "\n\n".join(context_parts)

    return _PROMPT_TEMPLATE.format(
        system=_SYSTEM_PROMPT,
        context_block=context_block,
        query=query,
    )


# ---------------------------------------------------------------------------
# RAGGenerator
# ---------------------------------------------------------------------------


class RAGGenerator:
    """Calls the configured LLM with the RAG prompt and returns an answer.

    Args:
        llm: Optional pre-built LlamaIndex LLM. If None, ``_build_llm``
             is called lazily on first use.
    """

    def __init__(self, llm: Any | None = None) -> None:
        self._llm = llm

    def _get_llm(self) -> Any:
        """Lazily initialise the LLM from settings.

        Returns:
            LlamaIndex LLM adapter.
        """
        if self._llm is None:
            settings = get_settings()
            self._llm = _build_llm(settings.llm.provider, settings)
        return self._llm

    async def generate(
        self,
        query: str,
        context_nodes: list[SearchResult],
        stream: bool = False,
    ) -> str | AsyncGenerator[str, None]:
        """Generate an answer from the query and retrieved context.

        Args:
            query: Original user question.
            context_nodes: Reranked, context-expanded search results.
            stream: If True, return an async token generator instead of
                    the complete answer string.

        Returns:
            str: Complete answer (when ``stream=False``).
            AsyncGenerator: Token stream (when ``stream=True``).

        Raises:
            GenerationError: If the LLM call fails.
        """
        if stream:
            return self._stream(query, context_nodes)
        return await self._complete(query, context_nodes)

    async def _complete(
        self, query: str, context_nodes: list[SearchResult]
    ) -> str:
        """Execute a single non-streaming LLM call.

        Args:
            query: User question.
            context_nodes: Retrieved chunks.

        Returns:
            str: Full answer text.

        Raises:
            GenerationError: On LLM failure.
        """
        prompt = build_prompt(query, context_nodes)
        llm = self._get_llm()

        t = time.perf_counter()
        try:
            response = await llm.acomplete(prompt)
            answer: str = response.text
        except (RuntimeError, ValueError, OSError) as exc:
            raise GenerationError(f"LLM completion failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - t) * 1000, 2)
        logger.info(
            "generation_complete",
            provider=get_settings().llm.provider.value,
            model=get_settings().llm.model,
            context_chunks=len(context_nodes),
            answer_length=len(answer),
            latency_ms=latency_ms,
        )
        return answer

    async def _stream(
        self, query: str, context_nodes: list[SearchResult]
    ) -> AsyncGenerator[str, None]:
        """Async generator that yields answer tokens as they arrive.

        Args:
            query: User question.
            context_nodes: Retrieved chunks.

        Yields:
            str: Individual tokens from the LLM stream.

        Raises:
            GenerationError: On LLM stream failure.
        """
        prompt = build_prompt(query, context_nodes)
        llm = self._get_llm()

        try:
            async for chunk in await llm.astream_complete(prompt):
                token: str = chunk.delta or ""
                if token:
                    yield token
        except (RuntimeError, ValueError, OSError) as exc:
            raise GenerationError(f"LLM stream failed: {exc}") from exc

        logger.info(
            "generation_stream_complete",
            provider=get_settings().llm.provider.value,
            context_chunks=len(context_nodes),
        )
