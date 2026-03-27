"""
Document parsing engine for kb-rag.

Strategy: LlamaParse (cloud, high-fidelity) → Unstructured (local fallback).
LlamaParse is tried first when an API key is configured. If the call fails after
retries, or if no key is present, Unstructured handles the file locally.

Why separate parser.py from loaders.py?
    Loaders own source-type routing and metadata assembly.
    The parser owns the binary → structured-text transformation.
    Keeping them separate makes it easy to swap parsing backends without
    touching the loader interface.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import structlog
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llama_index.core.schema import Document

from kb_rag.config import get_settings

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class ParseError(Exception):
    """Raised when all parsing strategies for a document have failed."""


# ---------------------------------------------------------------------------
# DocumentParser
# ---------------------------------------------------------------------------


class DocumentParser:
    """Two-tier PDF parser: LlamaParse cloud API → Unstructured local fallback.

    Usage
    -----
        parser = DocumentParser()
        docs = await parser.parse_pdf(Path("report.pdf"))
    """

    async def parse_pdf(self, path: Path) -> list[Document]:
        """Parse a PDF file into a list of LlamaIndex Documents.

        Tries LlamaParse first (if API key is configured). Falls back to
        Unstructured on any failure. Raises ``ParseError`` if both fail.

        Args:
            path: Absolute path to the PDF file.

        Returns:
            list[Document]: One Document per page, with page_number in metadata.

        Raises:
            ParseError: If both LlamaParse and Unstructured fail.
        """
        settings = get_settings()

        if settings.llama_parse.api_key:
            try:
                docs = await self._parse_with_llama_parse(path)
                logger.info(
                    "pdf_parsed",
                    parser="llama_parse",
                    path=str(path),
                    page_count=len(docs),
                )
                return docs
            except Exception as exc:
                logger.warning(
                    "llama_parse_failed_falling_back",
                    path=str(path),
                    error=str(exc),
                )

        try:
            docs = await asyncio.to_thread(self._parse_with_unstructured, path)
            logger.info(
                "pdf_parsed",
                parser="unstructured",
                path=str(path),
                page_count=len(docs),
            )
            return docs
        except Exception as exc:
            raise ParseError(
                f"All parsers failed for '{path}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # LlamaParse
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    async def _parse_with_llama_parse(self, path: Path) -> list[Document]:
        """Parse PDF via the LlamaParse cloud API with exponential backoff retry.

        Args:
            path: Path to the PDF file.

        Returns:
            list[Document]: LlamaParse result documents.
        """
        from llama_parse import LlamaParse  # type: ignore[import]

        settings = get_settings()
        parser = LlamaParse(
            api_key=settings.llama_parse.api_key,
            result_type=settings.llama_parse.result_type,
            num_workers=settings.llama_parse.num_workers,
            verbose=settings.llama_parse.verbose,
        )
        documents: list[Document] = await parser.aload_data(str(path))

        # Ensure page_number is present in every document's metadata
        for i, doc in enumerate(documents):
            doc.metadata.setdefault("page_number", i + 1)
            doc.metadata.setdefault("parser", "llama_parse")

        return documents

    # ------------------------------------------------------------------
    # Unstructured fallback
    # ------------------------------------------------------------------

    def _parse_with_unstructured(self, path: Path) -> list[Document]:
        """Parse PDF using the Unstructured library (runs in a thread).

        Groups extracted elements by page number and returns one Document
        per page so the metadata structure mirrors LlamaParse output.

        Args:
            path: Path to the PDF file.

        Returns:
            list[Document]: One Document per page.
        """
        from unstructured.partition.auto import partition  # type: ignore[import]

        elements = partition(filename=str(path))

        # Group element text by page number
        pages: dict[int, list[str]] = {}
        for element in elements:
            page_num = int(
                getattr(getattr(element, "metadata", None), "page_number", None) or 1
            )
            pages.setdefault(page_num, []).append(str(element))

        if not pages:
            raise ParseError(f"Unstructured extracted zero elements from '{path}'")

        documents: list[Document] = []
        for page_num in sorted(pages.keys()):
            content = "\n\n".join(pages[page_num])
            documents.append(
                Document(
                    text=content,
                    metadata={
                        "page_number": page_num,
                        "parser": "unstructured",
                    },
                )
            )

        return documents
