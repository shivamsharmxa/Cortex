"""
Document loaders for kb-rag.

Each loader handles one source type and returns a list of LlamaIndex
``Document`` objects with a standardised metadata schema.

Standardised metadata schema
-----------------------------
Every Document produced by any loader carries:

    source_type       str        'pdf' | 'markdown' | 'web' | 'notion'
    source_path       str|None   Local filesystem path
    source_url        str|None   Remote URL
    title             str|None   Extracted or inferred document title
    author            str|None   Document author
    created_at        str|None   ISO-8601 creation timestamp
    page_number       int|None   Page number (PDF only)
    heading_path      str|None   Breadcrumb of ancestor headings
    content_hash      str        SHA-256 hex digest of the raw source bytes

Loader summary
--------------
PDFLoader      LlamaParse (async, retried) → Unstructured fallback
MarkdownLoader Native parsing; YAML frontmatter via PyYAML
WebLoader      httpx async GET → BeautifulSoup readability → markdownify
NotionLoader   BeautifulSoup parsing of Notion HTML export files
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import structlog
from llama_index.core.schema import Document
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from kb_rag.ingestion.parser import DocumentParser, ParseError

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class IngestionError(Exception):
    """Raised when a loader cannot produce a document from the given source."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``.

    Args:
        data: Raw bytes to hash.

    Returns:
        str: 64-character lowercase hex string.
    """
    return hashlib.sha256(data).hexdigest()


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.utcnow().isoformat() + "Z"


def _base_metadata(
    source_type: str,
    source_path: str | None = None,
    source_url: str | None = None,
    title: str | None = None,
    author: str | None = None,
    created_at: str | None = None,
    page_number: int | None = None,
    heading_path: str | None = None,
    content_hash: str | None = None,
) -> dict[str, Any]:
    """Build the standard metadata dict for a Document.

    Args:
        source_type: Loader type identifier.
        source_path: Local file path.
        source_url: Remote URL.
        title: Document title.
        author: Document author.
        created_at: ISO-8601 creation timestamp.
        page_number: 1-based page number (PDFs only).
        heading_path: Heading breadcrumb string.
        content_hash: SHA-256 of the raw source content.

    Returns:
        dict: Populated metadata dictionary.
    """
    return {
        "source_type": source_type,
        "source_path": source_path,
        "source_url": source_url,
        "title": title,
        "author": author,
        "created_at": created_at or _now_iso(),
        "page_number": page_number,
        "heading_path": heading_path,
        "content_hash": content_hash,
    }


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLoader(ABC):
    """Abstract base class for all document loaders.

    Subclasses must implement ``load``.
    """

    @abstractmethod
    async def load(self, source: str) -> list[Document]:
        """Load a source into a list of LlamaIndex Documents.

        Args:
            source: File path or URL depending on the loader type.

        Returns:
            list[Document]: Documents with standardised metadata.

        Raises:
            IngestionError: If the source cannot be loaded.
        """


# ---------------------------------------------------------------------------
# PDF Loader
# ---------------------------------------------------------------------------


class PDFLoader(BaseLoader):
    """Load PDF files using LlamaParse (cloud) with Unstructured fallback.

    Delegates binary parsing to ``DocumentParser``.  The loader's job is
    assembling the standardised metadata and wrapping parser output.

    Args:
        parser: DocumentParser instance. Injected for testability.
    """

    def __init__(self, parser: DocumentParser | None = None) -> None:
        self._parser = parser or DocumentParser()

    async def load(self, source: str) -> list[Document]:
        """Load a PDF file.

        Args:
            source: Absolute or relative path to the PDF file.

        Returns:
            list[Document]: One Document per page with page_number in metadata.

        Raises:
            IngestionError: If the file does not exist or parsing fails.
        """
        path = Path(source).resolve()
        if not path.exists():
            raise IngestionError(f"PDF file not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise IngestionError(f"Expected .pdf extension, got: {path.suffix}")

        raw_bytes = path.read_bytes()
        content_hash = _sha256(raw_bytes)
        title = path.stem.replace("_", " ").replace("-", " ").title()

        try:
            parsed_docs = await self._parser.parse_pdf(path)
        except ParseError as exc:
            raise IngestionError(str(exc)) from exc

        documents: list[Document] = []
        for doc in parsed_docs:
            page_num = doc.metadata.get("page_number", 1)
            metadata = _base_metadata(
                source_type="pdf",
                source_path=str(path),
                title=title,
                page_number=page_num,
                content_hash=content_hash,
            )
            # Carry forward any extra metadata the parser produced
            merged = {**metadata, **{k: v for k, v in doc.metadata.items() if v is not None}}
            documents.append(Document(text=doc.get_content(), metadata=merged))

        logger.info(
            "pdf_loaded",
            path=str(path),
            page_count=len(documents),
            content_hash=content_hash,
        )
        return documents


# ---------------------------------------------------------------------------
# Markdown Loader
# ---------------------------------------------------------------------------


class MarkdownLoader(BaseLoader):
    """Load Markdown files with YAML frontmatter extraction.

    Extracts heading hierarchy and stores it as ``heading_path`` in the
    Document metadata. The heading_path reflects the deepest heading found
    in the file (useful for chunk-level provenance when the chunker splits
    within a section).

    Args:
        None
    """

    # Matches YAML frontmatter block between --- delimiters
    _FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

    async def load(self, source: str) -> list[Document]:
        """Load a Markdown file.

        Args:
            source: Absolute or relative path to the Markdown file.

        Returns:
            list[Document]: Single Document with frontmatter metadata merged.

        Raises:
            IngestionError: If the file does not exist or is not readable.
        """
        path = Path(source).resolve()
        if not path.exists():
            raise IngestionError(f"Markdown file not found: {path}")

        raw_text = path.read_text(encoding="utf-8")
        content_hash = _sha256(raw_text.encode("utf-8"))

        # Extract YAML frontmatter
        frontmatter: dict[str, Any] = {}
        body = raw_text
        match = self._FRONTMATTER_RE.match(raw_text)
        if match:
            try:
                import yaml  # type: ignore[import]

                frontmatter = yaml.safe_load(match.group(1)) or {}
            except Exception as exc:
                logger.warning(
                    "markdown_frontmatter_parse_failed",
                    path=str(path),
                    error=str(exc),
                )
            body = raw_text[match.end():]

        title = (
            frontmatter.get("title")
            or self._extract_h1(body)
            or path.stem.replace("-", " ").replace("_", " ").title()
        )
        author = frontmatter.get("author") or frontmatter.get("authors")
        if isinstance(author, list):
            author = ", ".join(author)

        created_at: str | None = None
        raw_date = frontmatter.get("date") or frontmatter.get("created_at")
        if raw_date:
            try:
                if isinstance(raw_date, datetime):
                    created_at = raw_date.isoformat() + "Z"
                else:
                    created_at = str(raw_date)
            except Exception:
                created_at = None

        heading_path = self._extract_heading_path(body)

        metadata = _base_metadata(
            source_type="markdown",
            source_path=str(path),
            title=title,
            author=author,
            created_at=created_at,
            heading_path=heading_path,
            content_hash=content_hash,
        )
        # Merge remaining frontmatter fields (tags, categories, etc.)
        for k, v in frontmatter.items():
            if k not in metadata and v is not None:
                metadata[k] = v

        doc = Document(text=body, metadata=metadata)

        logger.info(
            "markdown_loaded",
            path=str(path),
            title=title,
            content_hash=content_hash,
        )
        return [doc]

    @staticmethod
    def _extract_h1(text: str) -> str | None:
        """Return the text of the first H1 heading found in the Markdown body.

        Args:
            text: Markdown text (after frontmatter has been stripped).

        Returns:
            str | None: H1 heading text, or None if absent.
        """
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()
        return None

    @staticmethod
    def _extract_heading_path(text: str) -> str | None:
        """Build a breadcrumb string from the heading hierarchy.

        Tracks H1 → H2 → H3 as the document is scanned linearly. Returns
        the deepest path found, e.g. ``"Intro > Background > Method"``.

        Args:
            text: Markdown body text.

        Returns:
            str | None: Breadcrumb heading path, or None if no headings.
        """
        stack: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("### "):
                while len(stack) >= 3:
                    stack.pop()
                stack = stack[:2] + [stripped[4:].strip()]
            elif stripped.startswith("## "):
                while len(stack) >= 2:
                    stack.pop()
                stack = stack[:1] + [stripped[3:].strip()]
            elif stripped.startswith("# "):
                stack = [stripped[2:].strip()]

        return " > ".join(stack) if stack else None


# ---------------------------------------------------------------------------
# Web Loader
# ---------------------------------------------------------------------------


class WebLoader(BaseLoader):
    """Load a web page via httpx and convert it to Markdown.

    Content extraction strategy:
    1. Look for ``<article>`` element — most news/docs sites use it.
    2. Look for ``<main>`` or ``[role="main"]``.
    3. Largest ``<div>`` by text-content length as a last resort.
    4. Strip nav, header, footer, aside, script, style tags throughout.

    Args:
        timeout_seconds: HTTP request timeout.
        user_agent: User-agent header string.
    """

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        user_agent: str = "kb-rag/1.0 (+https://github.com/kb-rag)",
    ) -> None:
        self._timeout = timeout_seconds
        self._user_agent = user_agent

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def load(self, source: str) -> list[Document]:
        """Fetch a URL and return the main content as a Markdown Document.

        Args:
            source: URL to fetch.

        Returns:
            list[Document]: Single Document with extracted Markdown content.

        Raises:
            IngestionError: If the URL cannot be fetched or parsed.
        """
        import httpx  # type: ignore[import]
        from bs4 import BeautifulSoup  # type: ignore[import]
        from markdownify import markdownify as md  # type: ignore[import]

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                headers={"User-Agent": self._user_agent},
            ) as client:
                response = await client.get(source)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise IngestionError(f"HTTP error fetching '{source}': {exc}") from exc

        raw_html = response.text
        content_hash = _sha256(raw_html.encode("utf-8"))

        soup = BeautifulSoup(raw_html, "lxml")

        # Remove boilerplate elements before content extraction
        for tag in soup.find_all(["nav", "header", "footer", "aside", "script", "style"]):
            tag.decompose()

        # Extract the main content region
        content_el = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
            or self._largest_div(soup)
        )
        if content_el is None:
            content_el = soup.find("body") or soup

        # Extract title
        title: str | None = None
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            title = og_title["content"]
        elif soup.title and soup.title.string:
            title = soup.title.string.strip()
        elif soup.find("h1"):
            title = soup.find("h1").get_text(strip=True)

        # Extract author from meta tags
        author: str | None = None
        for attr in ("author", "article:author"):
            tag = soup.find("meta", attrs={"name": attr}) or soup.find(
                "meta", property=attr
            )
            if tag and tag.get("content"):
                author = tag["content"]
                break

        # Convert to Markdown
        markdown_text = md(str(content_el), heading_style="ATX", strip=["script", "style"])
        # Collapse excessive blank lines
        markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text).strip()

        if not markdown_text:
            raise IngestionError(f"No extractable text content found at '{source}'")

        parsed_url = urlparse(source)
        metadata = _base_metadata(
            source_type="web",
            source_url=source,
            title=title,
            author=author,
            content_hash=content_hash,
        )
        metadata["domain"] = parsed_url.netloc

        doc = Document(text=markdown_text, metadata=metadata)

        logger.info(
            "web_page_loaded",
            url=source,
            title=title,
            content_length=len(markdown_text),
            content_hash=content_hash,
        )
        return [doc]

    @staticmethod
    def _largest_div(soup: Any) -> Any:
        """Return the ``<div>`` with the most text content as a fallback.

        Args:
            soup: Parsed BeautifulSoup object.

        Returns:
            Tag | None: The div with the most text, or None if no divs exist.
        """
        divs = soup.find_all("div")
        if not divs:
            return None
        return max(divs, key=lambda d: len(d.get_text(strip=True)), default=None)


# ---------------------------------------------------------------------------
# Notion Loader
# ---------------------------------------------------------------------------


class NotionLoader(BaseLoader):
    """Load Notion HTML export files.

    Notion's exported HTML has a well-defined structure:
    - ``<h1 class="page-title">``  → page title
    - ``.properties`` block         → metadata (tags, dates, etc.)
    - Remaining body content        → page content

    Args:
        None
    """

    async def load(self, source: str) -> list[Document]:
        """Load a Notion HTML export file.

        Args:
            source: Path to the exported Notion HTML file.

        Returns:
            list[Document]: Single Document with Notion metadata extracted.

        Raises:
            IngestionError: If the file doesn't exist or is not valid Notion HTML.
        """
        from bs4 import BeautifulSoup  # type: ignore[import]
        from markdownify import markdownify as md  # type: ignore[import]

        path = Path(source).resolve()
        if not path.exists():
            raise IngestionError(f"Notion export file not found: {path}")

        raw_html = path.read_text(encoding="utf-8")
        content_hash = _sha256(raw_html.encode("utf-8"))

        soup = BeautifulSoup(raw_html, "lxml")

        # Extract title from Notion's page-title element
        title: str | None = None
        title_el = soup.find(class_="page-title") or soup.find("h1")
        if title_el:
            title = title_el.get_text(strip=True)
            title_el.decompose()

        # Extract properties (tags, creation date, custom fields)
        properties: dict[str, str] = {}
        props_el = soup.find(class_="properties")
        if props_el:
            for row in props_el.find_all(class_="property-row"):
                key_el = row.find(class_="property-name")
                val_el = row.find(class_="property-value")
                if key_el and val_el:
                    key = key_el.get_text(strip=True).lower().replace(" ", "_")
                    value = val_el.get_text(strip=True)
                    if key and value:
                        properties[key] = value
            props_el.decompose()

        # Extract creation date from properties or file mtime
        created_at: str | None = None
        for key in ("created", "created_at", "date", "created_time"):
            if key in properties:
                created_at = properties.pop(key)
                break
        if created_at is None:
            created_at = datetime.utcfromtimestamp(path.stat().st_mtime).isoformat() + "Z"

        # Extract tags
        tags: list[str] = []
        tags_raw = properties.pop("tags", "") or properties.pop("tag", "")
        if tags_raw:
            tags = [t.strip() for t in re.split(r"[,;]", tags_raw) if t.strip()]

        # Convert remaining body to Markdown
        body_el = soup.find("article") or soup.find("body") or soup
        for tag in body_el.find_all(["script", "style"]):
            tag.decompose()

        markdown_text = md(str(body_el), heading_style="ATX").strip()
        markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text)

        if not markdown_text:
            raise IngestionError(f"No text content extracted from Notion export: {path}")

        metadata = _base_metadata(
            source_type="notion",
            source_path=str(path),
            title=title,
            created_at=created_at,
            content_hash=content_hash,
        )
        metadata["tags"] = tags
        metadata["notion_properties"] = properties

        doc = Document(text=markdown_text, metadata=metadata)

        logger.info(
            "notion_page_loaded",
            path=str(path),
            title=title,
            tags=tags,
            content_hash=content_hash,
        )
        return [doc]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class LoaderFactory:
    """Creates the correct loader for a given source type.

    Usage
    -----
        loader = LoaderFactory.get("pdf")
        docs = await loader.load("/path/to/file.pdf")
    """

    _registry: dict[str, type[BaseLoader]] = {
        "pdf": PDFLoader,
        "markdown": MarkdownLoader,
        "md": MarkdownLoader,
        "web": WebLoader,
        "notion": NotionLoader,
    }

    @classmethod
    def get(cls, source_type: str) -> BaseLoader:
        """Return a loader instance for the given source type.

        Args:
            source_type: One of 'pdf', 'markdown', 'md', 'web', 'notion'.

        Returns:
            BaseLoader: Configured loader instance.

        Raises:
            IngestionError: If the source_type is not recognised.
        """
        loader_cls = cls._registry.get(source_type.lower())
        if loader_cls is None:
            supported = ", ".join(cls._registry.keys())
            raise IngestionError(
                f"Unknown source_type '{source_type}'. Supported: {supported}"
            )
        return loader_cls()

    @classmethod
    def get_for_path(cls, path: str) -> BaseLoader:
        """Infer the correct loader from a file extension.

        Args:
            path: File path string.

        Returns:
            BaseLoader: Loader matched by file extension.

        Raises:
            IngestionError: If the extension is not recognised.
        """
        suffix = Path(path).suffix.lower().lstrip(".")
        return cls.get(suffix)
