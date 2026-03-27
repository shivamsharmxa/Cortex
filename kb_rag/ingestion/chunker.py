"""
Document chunking strategies for kb-rag.

Two strategies are available, switchable via RETRIEVAL_CHUNKER_STRATEGY:

SemanticChunker
    Groups sentences by embedding similarity using LlamaIndex's
    SemanticSplitterNodeParser. Produces chunks that are semantically
    coherent rather than mechanically split by token count.
    Best for: diverse document types, heterogeneous content.

SentenceWindowChunker
    Splits at sentence boundaries and stores a configurable window of
    surrounding sentences in chunk metadata. At retrieval time,
    context_window.py expands the retrieved chunk using this window,
    giving the LLM more context without inflating the indexed embedding.
    Best for: dense technical text where adjacent sentences are interdependent.

Both strategies:
- Preserve all source document metadata on every output node.
- Count tokens with tiktoken (cl100k_base) and warn if any chunk > 1024 tokens.
- Return LlamaIndex TextNode objects compatible with all downstream components.
"""

from __future__ import annotations

import warnings
from typing import Any

import structlog
from llama_index.core.schema import BaseNode, Document, TextNode

from kb_rag.config import ChunkerStrategy, get_settings

logger = structlog.get_logger(__name__)

# Token limit above which a warning is emitted per chunk
_CHUNK_TOKEN_WARN_THRESHOLD = 1024


# ---------------------------------------------------------------------------
# Token counter (shared)
# ---------------------------------------------------------------------------


def _count_tokens(text: str) -> int:
    """Count tokens in text using tiktoken cl100k_base encoding.

    Falls back to a word-count approximation (÷ 0.75) if tiktoken is
    unavailable to keep the chunker functional without the dependency.

    Args:
        text: Text to tokenize.

    Returns:
        int: Approximate token count.
    """
    try:
        import tiktoken  # type: ignore[import]

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text, disallowed_special=()))
    except ImportError:
        # Rough approximation: 1 token ≈ 0.75 words
        return int(len(text.split()) / 0.75)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaseChunker:
    """Abstract base for all chunking strategies.

    Subclasses must implement ``chunk(documents)``.
    """

    def chunk(self, documents: list[Document]) -> list[TextNode]:
        """Split documents into chunk nodes.

        Args:
            documents: Source documents returned by a loader.

        Returns:
            list[TextNode]: Chunk nodes ready for embedding and storage.
        """
        raise NotImplementedError

    def _annotate_token_counts(self, nodes: list[TextNode]) -> list[TextNode]:
        """Add token_count to each node's metadata and warn on oversized chunks.

        Args:
            nodes: Chunk nodes to annotate.

        Returns:
            list[TextNode]: Same nodes with ``token_count`` populated.
        """
        for node in nodes:
            count = _count_tokens(node.get_content())
            node.metadata["token_count"] = count
            if count > _CHUNK_TOKEN_WARN_THRESHOLD:
                logger.warning(
                    "chunk_exceeds_token_limit",
                    token_count=count,
                    threshold=_CHUNK_TOKEN_WARN_THRESHOLD,
                    node_id=node.node_id,
                    source=node.metadata.get("source_path") or node.metadata.get("source_url"),
                )
        return nodes

    def _propagate_metadata(
        self, nodes: list[BaseNode], source_metadata: dict[str, Any]
    ) -> list[TextNode]:
        """Merge source document metadata into every node's metadata dict.

        LlamaIndex node parsers carry forward the metadata that was already
        on the Document object. This helper merges any *additional* fields
        from ``source_metadata`` that the parser may not have propagated.

        Args:
            nodes: Nodes produced by the parser.
            source_metadata: Original document metadata to ensure is present.

        Returns:
            list[TextNode]: Typed TextNode list with merged metadata.
        """
        result: list[TextNode] = []
        for node in nodes:
            merged = {**source_metadata, **node.metadata}
            text_node = TextNode(
                text=node.get_content(),
                metadata=merged,
                id_=node.node_id,
            )
            result.append(text_node)
        return result


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class SemanticChunker(BaseChunker):
    """Groups sentences by embedding similarity using SemanticSplitterNodeParser.

    Chunks are semantically coherent — the splitter adds a breakpoint when
    the cosine similarity between adjacent sentence embeddings drops below
    the ``breakpoint_percentile_threshold``.

    Args:
        embed_model: LlamaIndex embedding model. If None, the default from
                     LlamaIndex global settings is used.
        buffer_size: Number of sentences to group before measuring similarity.
        breakpoint_percentile_threshold: Percentile of similarity drop that
            triggers a chunk boundary (95 = very conservative splits).
    """

    def __init__(
        self,
        embed_model: Any | None = None,
        buffer_size: int = 1,
        breakpoint_percentile_threshold: int = 95,
    ) -> None:
        self._embed_model = embed_model
        self._buffer_size = buffer_size
        self._breakpoint_percentile_threshold = breakpoint_percentile_threshold

    def chunk(self, documents: list[Document]) -> list[TextNode]:
        """Chunk documents using semantic similarity breakpoints.

        Args:
            documents: Source documents to chunk.

        Returns:
            list[TextNode]: Semantically coherent chunk nodes.
        """
        from llama_index.core.node_parser import (  # type: ignore[import]
            SemanticSplitterNodeParser,
        )

        settings = get_settings()

        kwargs: dict[str, Any] = {
            "buffer_size": self._buffer_size,
            "breakpoint_percentile_threshold": self._breakpoint_percentile_threshold,
        }
        if self._embed_model is not None:
            kwargs["embed_model"] = self._embed_model

        parser = SemanticSplitterNodeParser(**kwargs)

        all_nodes: list[TextNode] = []
        for doc in documents:
            raw_nodes = parser.get_nodes_from_documents([doc])
            nodes = self._propagate_metadata(raw_nodes, doc.metadata)

            # Assign chunk_index within this document
            for idx, node in enumerate(nodes):
                node.metadata["chunk_index"] = idx

            nodes = self._annotate_token_counts(nodes)

            logger.info(
                "document_chunked",
                strategy="semantic",
                source=doc.metadata.get("source_path") or doc.metadata.get("source_url"),
                chunk_count=len(nodes),
                avg_tokens=int(
                    sum(n.metadata.get("token_count", 0) for n in nodes) / max(len(nodes), 1)
                ),
            )
            all_nodes.extend(nodes)

        return all_nodes


# ---------------------------------------------------------------------------
# SentenceWindowChunker
# ---------------------------------------------------------------------------


class SentenceWindowChunker(BaseChunker):
    """Splits at sentence boundaries and stores a surrounding context window.

    The sentence window is stored in ``node.metadata["sentence_window"]``.
    It is NOT stored in the vector index — only the core sentence is embedded.
    At retrieval time, ``retrieval/context_window.py`` expands the retrieved
    chunk by substituting the window for the bare sentence before sending to
    the LLM.

    Args:
        window_size: Number of surrounding sentences to capture on each side.
    """

    def __init__(self, window_size: int | None = None) -> None:
        settings = get_settings()
        self._window_size = window_size or settings.retrieval.sentence_window_size

    def chunk(self, documents: list[Document]) -> list[TextNode]:
        """Chunk documents using sentence-window splitting.

        Args:
            documents: Source documents to chunk.

        Returns:
            list[TextNode]: Sentence-level chunk nodes with window in metadata.
        """
        from llama_index.core.node_parser import (  # type: ignore[import]
            SentenceWindowNodeParser,
        )

        parser = SentenceWindowNodeParser.from_defaults(
            window_size=self._window_size,
            window_metadata_key="sentence_window",
            original_text_metadata_key="original_sentence",
        )

        all_nodes: list[TextNode] = []
        for doc in documents:
            raw_nodes = parser.get_nodes_from_documents([doc])
            nodes = self._propagate_metadata(raw_nodes, doc.metadata)

            for idx, node in enumerate(nodes):
                node.metadata["chunk_index"] = idx

            nodes = self._annotate_token_counts(nodes)

            logger.info(
                "document_chunked",
                strategy="sentence_window",
                window_size=self._window_size,
                source=doc.metadata.get("source_path") or doc.metadata.get("source_url"),
                chunk_count=len(nodes),
                avg_tokens=int(
                    sum(n.metadata.get("token_count", 0) for n in nodes) / max(len(nodes), 1)
                ),
            )
            all_nodes.extend(nodes)

        return all_nodes


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class ChunkerFactory:
    """Creates the correct chunker based on application settings."""

    @staticmethod
    def get(embed_model: Any | None = None) -> BaseChunker:
        """Return the configured chunker instance.

        Args:
            embed_model: Optional embedding model for SemanticChunker.
                         Ignored for SentenceWindowChunker.

        Returns:
            BaseChunker: The configured chunker.
        """
        settings = get_settings()
        strategy = settings.retrieval.chunker_strategy

        if strategy == ChunkerStrategy.SEMANTIC:
            return SemanticChunker(
                embed_model=embed_model,
                breakpoint_percentile_threshold=95,
            )
        return SentenceWindowChunker(window_size=settings.retrieval.sentence_window_size)
