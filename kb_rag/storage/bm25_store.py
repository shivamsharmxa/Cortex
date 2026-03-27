"""
BM25 sparse keyword index for kb-rag.

Maintains an in-memory BM25Okapi index (rank_bm25 library) that is
serialised to Redis on every update and restored from Redis on startup.

Why BM25?
    Dense embeddings miss exact keyword matches for rare terms (proper nouns,
    version numbers, product codes). BM25 complements dense retrieval by
    scoring documents using TF-IDF-style statistics. The hybrid retriever
    fuses both scores via Reciprocal Rank Fusion.

Tokenisation pipeline
    text → lowercase → remove NLTK stopwords → PorterStemmer stems
    This normalisation dramatically improves recall for morphological variants
    (e.g. "running" and "runs" both become "run").

Persistence
    The (BM25Okapi index, chunk_ids list) tuple is pickled and stored in
    Redis under ``kb-rag:bm25:index``. On startup the store loads from Redis;
    if the key is absent it rebuilds from the PostgreSQL chunks table. This
    means the BM25 index survives process restarts without a full rebuild.

Thread safety
    The in-memory index is rebuilt atomically — the ``_index`` attribute is
    replaced in a single assignment after the new index is fully built, so
    concurrent reads see either the old or new index, never a partial one.
"""

from __future__ import annotations

import pickle
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# Redis key for the serialised BM25 index
_BM25_REDIS_KEY = "kb-rag:bm25:index"

# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class BM25StoreError(Exception):
    """Raised when the BM25 store encounters an unrecoverable error."""


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------


class _Tokenizer:
    """Lowercase → stopword removal → Porter stemming tokeniser.

    Lazily loads NLTK resources on first use so the import doesn't trigger
    a download at module import time.
    """

    _stopwords: set[str] | None = None
    _stemmer: Any = None

    @classmethod
    def _ensure_resources(cls) -> None:
        """Download NLTK resources if not already present."""
        if cls._stopwords is None:
            import nltk  # type: ignore[import]
            from nltk.corpus import stopwords  # type: ignore[import]
            from nltk.stem import PorterStemmer  # type: ignore[import]

            for resource in ("stopwords", "punkt"):
                try:
                    nltk.data.find(f"tokenizers/{resource}")
                except LookupError:
                    nltk.download(resource, quiet=True)

            cls._stopwords = set(stopwords.words("english"))
            cls._stemmer = PorterStemmer()

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """Tokenise text for BM25 indexing or querying.

        Args:
            text: Raw text string.

        Returns:
            list[str]: Normalised, stemmed tokens with stopwords removed.
        """
        cls._ensure_resources()
        assert cls._stopwords is not None
        assert cls._stemmer is not None

        tokens = text.lower().split()
        return [
            cls._stemmer.stem(tok)
            for tok in tokens
            if tok.isalpha() and tok not in cls._stopwords
        ]


# ---------------------------------------------------------------------------
# BM25 result type
# ---------------------------------------------------------------------------


class BM25Result:
    """A single result from a BM25 keyword search.

    Attributes:
        chunk_id: Identifier of the matching chunk.
        score: BM25 relevance score (higher = more relevant).
        rank: 1-based rank in the result list.
    """

    __slots__ = ("chunk_id", "score", "rank")

    def __init__(self, chunk_id: str, score: float, rank: int) -> None:
        self.chunk_id = chunk_id
        self.score = score
        self.rank = rank


# ---------------------------------------------------------------------------
# BM25Store
# ---------------------------------------------------------------------------


class BM25Store:
    """In-memory BM25Okapi index with Redis persistence.

    Args:
        redis_client: Async Redis client (``redis.asyncio.Redis``).
    """

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client
        self._index: Any = None           # BM25Okapi instance
        self._chunk_ids: list[str] = []   # maps BM25 row index → chunk UUID string

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def load(self) -> None:
        """Load the BM25 index from Redis.

        If the Redis key is absent the index starts empty. Call
        ``rebuild_from_db()`` to populate from PostgreSQL.
        """
        raw: bytes | None = await self._redis.get(_BM25_REDIS_KEY)
        if raw is not None:
            try:
                self._index, self._chunk_ids = pickle.loads(raw)  # noqa: S301
                logger.info(
                    "bm25_index_loaded_from_redis",
                    doc_count=len(self._chunk_ids),
                )
            except Exception as exc:
                logger.warning("bm25_redis_load_failed", error=str(exc))
                self._index = None
                self._chunk_ids = []
        else:
            logger.info("bm25_index_not_in_redis_starting_empty")

    async def _persist(self) -> None:
        """Serialise the current index to Redis.

        Uses pickle because BM25Okapi contains numpy arrays that are not
        JSON-serialisable. The data never leaves the private Redis instance
        so pickle's security model is acceptable here.
        """
        if self._index is None:
            return
        payload = pickle.dumps((self._index, self._chunk_ids))
        await self._redis.set(_BM25_REDIS_KEY, payload)
        logger.debug("bm25_index_persisted", doc_count=len(self._chunk_ids))

    # ------------------------------------------------------------------
    # Index mutation
    # ------------------------------------------------------------------

    async def add_chunks(
        self, chunks: list[dict[str, Any]]
    ) -> None:
        """Add new chunks to the BM25 index and persist to Redis.

        Rebuilds the full index from scratch because BM25Okapi is an
        immutable data structure once created (IDF scores depend on the
        full corpus, so partial updates aren't possible without recalculation).

        Args:
            chunks: List of dicts with at least ``id`` (str) and
                    ``content`` (str) keys.
        """
        from rank_bm25 import BM25Okapi  # type: ignore[import]

        # Merge new chunks with existing ones
        new_ids = [str(c["id"]) for c in chunks]
        new_contents = [c["content"] for c in chunks]

        # We need the existing tokenised corpus — stored implicitly in the
        # BM25Okapi object. Rebuild from scratch by re-tokenising new + existing.
        # For large corpora this is the right trade-off: index build is fast
        # (seconds for 100k docs) and correctness is guaranteed.
        existing_corpus = (
            self._index.corpus if self._index is not None else []
        )
        existing_ids = list(self._chunk_ids)

        new_corpus = [_Tokenizer.tokenize(text) for text in new_contents]
        full_corpus = list(existing_corpus) + new_corpus
        full_ids = existing_ids + new_ids

        if not full_corpus:
            return

        self._index = BM25Okapi(full_corpus)
        # Attach the raw corpus so we can merge it again on the next update
        self._index.corpus = full_corpus
        self._chunk_ids = full_ids

        await self._persist()

        logger.info(
            "bm25_index_updated",
            added=len(chunks),
            total=len(full_ids),
        )

    async def remove_document(self, document_id: str) -> None:
        """Remove all chunks belonging to a document from the index.

        Args:
            document_id: UUID string of the document to remove.
        """
        if self._index is None:
            return

        from rank_bm25 import BM25Okapi  # type: ignore[import]

        # Filter out chunks whose metadata records this document_id
        # Chunk IDs are stored as plain UUIDs, not document_ids, so we
        # need a separate mapping. For simplicity we store doc_id in the
        # chunk_id string using the format "doc_id::chunk_id" during ingestion
        # when document context is available.
        # If a plain UUID is stored, we skip (no-op for unknown docs).
        surviving_ids = []
        surviving_corpus: list[list[str]] = []

        corpus = self._index.corpus if hasattr(self._index, "corpus") else []
        for chunk_id, tokens in zip(self._chunk_ids, corpus):
            if not chunk_id.startswith(document_id):
                surviving_ids.append(chunk_id)
                surviving_corpus.append(tokens)

        removed = len(self._chunk_ids) - len(surviving_ids)
        if removed == 0:
            return

        if surviving_corpus:
            self._index = BM25Okapi(surviving_corpus)
            self._index.corpus = surviving_corpus
        else:
            self._index = None

        self._chunk_ids = surviving_ids
        await self._persist()

        logger.info(
            "bm25_chunks_removed",
            document_id=document_id,
            removed_count=removed,
            remaining=len(surviving_ids),
        )

    async def rebuild_from_db(
        self, async_session_factory: Any
    ) -> None:
        """Rebuild the entire BM25 index from the PostgreSQL chunks table.

        Called on startup if the Redis key is absent. Loads all chunk
        content in a single query and rebuilds the BM25Okapi index.

        Args:
            async_session_factory: SQLAlchemy async_sessionmaker instance.
        """
        from rank_bm25 import BM25Okapi  # type: ignore[import]
        from sqlalchemy import select

        from kb_rag.storage.models import Chunk

        logger.info("bm25_rebuild_start")

        async with async_session_factory() as session:
            rows = (
                await session.execute(select(Chunk.id, Chunk.content))
            ).all()

        if not rows:
            logger.info("bm25_rebuild_skipped_empty_db")
            return

        chunk_ids = [str(row.id) for row in rows]
        corpus = [_Tokenizer.tokenize(row.content) for row in rows]

        self._index = BM25Okapi(corpus)
        self._index.corpus = corpus
        self._chunk_ids = chunk_ids

        await self._persist()
        logger.info("bm25_rebuild_complete", doc_count=len(chunk_ids))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int) -> list[BM25Result]:
        """Search the BM25 index for the most relevant chunks.

        Args:
            query: Raw query text (will be tokenised internally).
            top_k: Maximum number of results to return.

        Returns:
            list[BM25Result]: Top-k results ordered by BM25 score (desc).
                              Returns empty list if the index is empty.
        """
        if self._index is None or not self._chunk_ids:
            return []

        query_tokens = _Tokenizer.tokenize(query)
        if not query_tokens:
            return []

        scores: list[float] = self._index.get_scores(query_tokens).tolist()

        # Pair scores with chunk_ids, sort descending, take top_k
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        results = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            if score <= 0:
                break  # BM25 scores are non-negative; stop at zero
            results.append(
                BM25Result(
                    chunk_id=self._chunk_ids[idx],
                    score=score,
                    rank=rank,
                )
            )

        logger.debug(
            "bm25_search_complete",
            query_tokens=query_tokens,
            returned=len(results),
            top_score=results[0].score if results else 0,
        )
        return results

    @property
    def doc_count(self) -> int:
        """Number of documents currently in the index.

        Returns:
            int: Index size.
        """
        return len(self._chunk_ids)
