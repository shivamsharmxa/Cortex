"""
Retrieval-time context expansion for kb-rag.

After reranking, each chunk is expanded before being handed to the LLM.
Two expansion strategies are supported:

SentenceWindow expansion
    The SentenceWindowChunker stored surrounding sentences in
    ``metadata["sentence_window"]`` at ingestion time. We replace the bare
    sentence with this richer window so the LLM sees more context without
    the vector index having to store or rank the surrounding text.

    Example
        Stored in index: "The study found a 12% improvement."
        Expanded:        "Methods were evaluated on three datasets.
                          The study found a 12% improvement.
                          This exceeds the baseline by two standard deviations."

Adjacent-chunk expansion (SemanticChunker)
    When ``RETRIEVAL_EXPAND_ADJACENT_CHUNKS=true``, the n=1 chunks
    immediately before and after each result are fetched from the DB and
    concatenated. Controlled by a flag to keep latency predictable.

In both cases the *original* chunk content (the indexed text) is preserved
in ``metadata["original_content"]`` so citations still point to the correct
source fragment, not the expanded context.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import structlog

from kb_rag.config import get_settings
from kb_rag.storage.vector_store import SearchResult, VectorStore

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# ContextWindowExpander
# ---------------------------------------------------------------------------


class ContextWindowExpander:
    """Expands retrieved chunks with surrounding context before generation.

    Args:
        vector_store: Used to fetch adjacent chunks for SemanticChunker results.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self._vector_store = vector_store

    async def expand(self, results: list[SearchResult]) -> list[SearchResult]:
        """Expand each result's content with its surrounding context.

        Expansion strategy is chosen per-result based on the presence of
        ``sentence_window`` in metadata:
        - If present  → SentenceWindow expansion (no DB call required).
        - If absent   → Adjacent-chunk expansion (DB call, only if config flag set).

        The original chunk text is always preserved in
        ``metadata["original_content"]`` for citation purposes.

        Args:
            results: Reranked search results.

        Returns:
            list[SearchResult]: Results with ``content`` replaced by expanded text.
        """
        settings = get_settings()
        expand_adjacent = settings.retrieval.expand_adjacent_chunks

        expanded: list[SearchResult] = []
        for result in results:
            meta = result.metadata

            if meta.get("sentence_window"):
                # ── SentenceWindow: use the pre-stored window ─────────
                updated = _with_expanded_content(
                    result,
                    expanded_content=meta["sentence_window"],
                )
                expanded.append(updated)
                logger.debug(
                    "context_expanded_sentence_window",
                    chunk_id=str(result.chunk_id),
                    original_len=len(result.content),
                    expanded_len=len(meta["sentence_window"]),
                )

            elif expand_adjacent:
                # ── SemanticChunker: fetch n=1 adjacent chunks ────────
                chunk_index = int(meta.get("chunk_index", 0))
                try:
                    adjacent = await self._vector_store.get_adjacent_chunks(
                        result.document_id, chunk_index, n=1
                    )
                except Exception as exc:
                    logger.warning(
                        "adjacent_chunk_fetch_failed",
                        chunk_id=str(result.chunk_id),
                        error=str(exc),
                    )
                    expanded.append(result)
                    continue

                expanded_content = _build_adjacent_context(result.content, chunk_index, adjacent)
                updated = _with_expanded_content(result, expanded_content)
                expanded.append(updated)
                logger.debug(
                    "context_expanded_adjacent",
                    chunk_id=str(result.chunk_id),
                    adjacent_count=len(adjacent),
                    expanded_len=len(expanded_content),
                )

            else:
                # ── No expansion — pass through unchanged ─────────────
                expanded.append(result)

        return expanded


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _with_expanded_content(
    result: SearchResult,
    expanded_content: str,
) -> SearchResult:
    """Return a copy of result with the content replaced and original preserved.

    Args:
        result: Original search result.
        expanded_content: New content string to use as the context for the LLM.

    Returns:
        SearchResult: Copy with updated content and original_content in metadata.
    """
    updated_metadata = {
        **result.metadata,
        "original_content": result.content,
    }
    return dataclasses.replace(
        result,
        content=expanded_content,
        metadata=updated_metadata,
    )


def _build_adjacent_context(
    core_content: str,
    core_index: int,
    adjacent_chunks: list[Any],  # list of Chunk ORM objects
) -> str:
    """Concatenate adjacent chunk content around the core chunk.

    Chunks are inserted in document order (by chunk_index):
    ``[before_text]\\n\\n[core_content]\\n\\n[after_text]``

    Args:
        core_content: The text of the retrieved chunk.
        core_index: The chunk_index of the retrieved chunk.
        adjacent_chunks: ORM Chunk objects immediately before/after.

    Returns:
        str: Combined context string.
    """
    before_parts: list[str] = []
    after_parts: list[str] = []

    for chunk in adjacent_chunks:
        if chunk.chunk_index < core_index:
            before_parts.append(chunk.content)
        elif chunk.chunk_index > core_index:
            after_parts.append(chunk.content)

    parts: list[str] = []
    if before_parts:
        parts.extend(before_parts)
    parts.append(core_content)
    if after_parts:
        parts.extend(after_parts)

    return "\n\n".join(parts)
