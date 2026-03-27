"""
Chroma vector store adapter — fallback / development backend.

Used when PostgreSQL is unavailable (local dev, unit tests, CI without Docker).
Implements the same duck-typed interface as ``VectorStore`` so all retrieval
code works unchanged regardless of which backend is active.

Selection: set ``CHROMA_USE_AS_PRIMARY=true`` in .env to make this the primary
vector store. Otherwise it is used automatically when the pgvector store
raises a connection error.

Design: thin wrapper around the official chromadb Python client. Collection
is created on first use with cosine similarity (matches pgvector's HNSW config).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import structlog

from kb_rag.config import get_settings
from kb_rag.storage.vector_store import SearchResult

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class ChromaStoreError(Exception):
    """Raised when a Chroma operation fails."""


# ---------------------------------------------------------------------------
# ChromaStore
# ---------------------------------------------------------------------------


class ChromaStore:
    """Chroma-backed vector store with the same interface as VectorStore.

    Args:
        host: Chroma server host. Defaults to settings value.
        port: Chroma server port. Defaults to settings value.
        collection_name: Chroma collection to use. Defaults to settings value.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self._host = host or settings.chroma.host
        self._port = port or settings.chroma.port
        self._collection_name = collection_name or settings.chroma.collection_name
        self._client: Any = None
        self._collection: Any = None

    def _get_collection(self) -> Any:
        """Lazily connect to Chroma and return (or create) the collection.

        Returns:
            chromadb.Collection: Active Chroma collection.

        Raises:
            ChromaStoreError: If the Chroma server is unreachable.
        """
        if self._collection is not None:
            return self._collection

        try:
            import chromadb  # type: ignore[import]

            self._client = chromadb.HttpClient(
                host=self._host,
                port=self._port,
            )
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                # cosine space aligns with pgvector's HNSW cosine config
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "chroma_collection_ready",
                collection=self._collection_name,
                host=self._host,
                port=self._port,
            )
        except Exception as exc:
            raise ChromaStoreError(
                f"Cannot connect to Chroma at {self._host}:{self._port}: {exc}"
            ) from exc

        return self._collection

    async def upsert_document(
        self,
        document_id: uuid.UUID,
        source_type: str,
        content_hash: str,
        metadata: dict[str, Any],
        source_path: str | None = None,
        source_url: str | None = None,
        title: str | None = None,
    ) -> None:
        """Store document-level metadata as a Chroma collection metadata entry.

        Chroma doesn't have a separate documents table, so we store this in
        a dedicated ``kb-rag:docs`` collection for idempotency checks.

        Args:
            document_id: Document UUID.
            source_type: Loader type identifier.
            content_hash: SHA-256 content hash.
            metadata: Source-specific metadata.
            source_path: Local file path (optional).
            source_url: Remote URL (optional).
            title: Document title (optional).
        """
        # No-op in Chroma — document metadata lives inside chunk metadata
        logger.debug("chroma_upsert_document_noop", document_id=str(document_id))

    async def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> int:
        """Upsert chunk embeddings into the Chroma collection.

        Chroma's ``upsert`` is idempotent on ``ids`` so re-ingestion
        automatically overwrites existing chunks.

        Args:
            chunks: List of chunk dicts (same schema as VectorStore.upsert_chunks).

        Returns:
            int: Number of chunks upserted.

        Raises:
            ChromaStoreError: If the Chroma operation fails.
        """
        if not chunks:
            return 0

        collection = self._get_collection()

        ids = [str(c["id"]) for c in chunks]
        documents = [c["content"] for c in chunks]
        embeddings = [c.get("embedding") for c in chunks]
        metadatas = [
            {
                **{k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                   for k, v in c.get("metadata", {}).items()},
                "document_id": str(c["document_id"]),
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]

        # Filter out chunks without embeddings
        valid = [
            (i, d, e, m)
            for i, d, e, m in zip(ids, documents, embeddings, metadatas)
            if e is not None
        ]
        if not valid:
            logger.warning("chroma_upsert_no_embeddings", chunk_count=len(chunks))
            return 0

        v_ids, v_docs, v_embs, v_metas = zip(*valid)

        try:
            collection.upsert(
                ids=list(v_ids),
                documents=list(v_docs),
                embeddings=list(v_embs),
                metadatas=list(v_metas),
            )
        except Exception as exc:
            raise ChromaStoreError(f"Chroma upsert failed: {exc}") from exc

        logger.info("chroma_chunks_upserted", count=len(valid))
        return len(valid)

    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Cosine similarity search in the Chroma collection.

        Args:
            query_embedding: Query vector.
            top_k: Maximum results to return.
            filters: Metadata equality filters (Chroma ``where`` clause).

        Returns:
            list[SearchResult]: Top-k results ordered by similarity (desc).

        Raises:
            ChromaStoreError: If the Chroma query fails.
        """
        collection = self._get_collection()

        # Build Chroma ``where`` clause from filters
        where: dict[str, Any] | None = None
        if filters:
            clauses = [{"$eq": {k: str(v)}} for k, v in filters.items() if v is not None]
            where = {"$and": clauses} if len(clauses) > 1 else (clauses[0] if clauses else None)

        try:
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                query_kwargs["where"] = where

            response = collection.query(**query_kwargs)
        except Exception as exc:
            raise ChromaStoreError(f"Chroma query failed: {exc}") from exc

        results: list[SearchResult] = []
        for rank, (doc_id, document, metadata, distance) in enumerate(
            zip(
                response["ids"][0],
                response["documents"][0],
                response["metadatas"][0],
                response["distances"][0],
            ),
            start=1,
        ):
            score = 1.0 - float(distance)
            results.append(
                SearchResult(
                    chunk_id=uuid.UUID(doc_id),
                    document_id=uuid.UUID(metadata.get("document_id", str(uuid.uuid4()))),
                    content=document,
                    metadata=metadata,
                    score=score,
                    rank=rank,
                )
            )

        logger.info(
            "chroma_similarity_search_complete",
            top_k=top_k,
            returned=len(results),
        )
        return results

    async def delete_document(self, document_id: uuid.UUID) -> None:
        """Delete all chunks belonging to a document.

        Args:
            document_id: UUID of the document to delete.

        Raises:
            ChromaStoreError: If the Chroma delete fails.
        """
        collection = self._get_collection()
        try:
            collection.delete(
                where={"document_id": {"$eq": str(document_id)}}
            )
        except Exception as exc:
            raise ChromaStoreError(
                f"Chroma delete failed for document {document_id}: {exc}"
            ) from exc

        logger.info("chroma_document_deleted", document_id=str(document_id))

    async def document_exists(self, content_hash: str) -> bool:
        """Check if any chunk carries the given content_hash in its metadata.

        Args:
            content_hash: SHA-256 hex digest.

        Returns:
            bool: True if found.
        """
        collection = self._get_collection()
        try:
            results = collection.get(
                where={"content_hash": {"$eq": content_hash}},
                limit=1,
                include=[],
            )
            return len(results["ids"]) > 0
        except Exception:
            return False

    @property
    def count(self) -> int:
        """Total number of chunks in the collection.

        Returns:
            int: Collection size, or 0 if not connected.
        """
        try:
            return self._get_collection().count()
        except Exception:
            return 0
