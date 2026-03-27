"""
Unit tests for kb_rag/ingestion/loaders.py.

All external I/O (file reads, HTTP requests, LlamaParse API, Unstructured)
is mocked so the tests run fully offline.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.schema import Document

from kb_rag.ingestion.loaders import (
    IngestionError,
    LoaderFactory,
    MarkdownLoader,
    NotionLoader,
    PDFLoader,
    WebLoader,
    _sha256,
)


# =============================================================================
# Helpers
# =============================================================================


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# =============================================================================
# _sha256 utility
# =============================================================================


def test_sha256_returns_64_char_hex() -> None:
    assert len(_sha256(b"hello")) == 64
    assert all(c in "0123456789abcdef" for c in _sha256(b"hello"))


def test_sha256_deterministic() -> None:
    assert _sha256(b"abc") == _sha256(b"abc")


# =============================================================================
# PDFLoader
# =============================================================================


class TestPDFLoader:
    """Tests for PDFLoader."""

    @pytest.mark.asyncio
    async def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        loader = PDFLoader()
        with pytest.raises(IngestionError, match="not found"):
            await loader.load(str(tmp_path / "nonexistent.pdf"))

    @pytest.mark.asyncio
    async def test_raises_on_wrong_extension(self, tmp_path: Path) -> None:
        f = tmp_path / "report.txt"
        f.write_bytes(b"data")
        loader = PDFLoader()
        with pytest.raises(IngestionError, match="Expected .pdf"):
            await loader.load(str(f))

    @pytest.mark.asyncio
    async def test_returns_documents_with_required_metadata(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake content")

        mock_parser = MagicMock()
        mock_parser.parse_pdf = AsyncMock(
            return_value=[
                Document(text="Page one text", metadata={"page_number": 1, "parser": "unstructured"}),
                Document(text="Page two text", metadata={"page_number": 2, "parser": "unstructured"}),
            ]
        )

        loader = PDFLoader(parser=mock_parser)
        docs = await loader.load(str(pdf_path))

        assert len(docs) == 2
        for doc in docs:
            assert doc.metadata["source_type"] == "pdf"
            assert doc.metadata["source_path"] == str(pdf_path)
            assert doc.metadata["content_hash"] is not None
            assert len(doc.metadata["content_hash"]) == 64

    @pytest.mark.asyncio
    async def test_content_hash_matches_file_bytes(self, tmp_path: Path) -> None:
        content = b"%PDF-1.4 known content"
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(content)

        mock_parser = MagicMock()
        mock_parser.parse_pdf = AsyncMock(
            return_value=[Document(text="text", metadata={"page_number": 1})]
        )

        loader = PDFLoader(parser=mock_parser)
        docs = await loader.load(str(pdf_path))

        assert docs[0].metadata["content_hash"] == _sha256(content)


# =============================================================================
# MarkdownLoader
# =============================================================================


class TestMarkdownLoader:
    """Tests for MarkdownLoader."""

    @pytest.mark.asyncio
    async def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        loader = MarkdownLoader()
        with pytest.raises(IngestionError, match="not found"):
            await loader.load(str(tmp_path / "missing.md"))

    @pytest.mark.asyncio
    async def test_extracts_frontmatter(self, tmp_path: Path) -> None:
        md_file = tmp_path / "doc.md"
        md_file.write_text(
            "---\ntitle: My Doc\nauthor: Alice\ndate: 2024-01-15\n---\n# Hello\nBody text.",
            encoding="utf-8",
        )
        loader = MarkdownLoader()
        docs = await loader.load(str(md_file))

        assert len(docs) == 1
        meta = docs[0].metadata
        assert meta["title"] == "My Doc"
        assert meta["author"] == "Alice"
        assert meta["source_type"] == "markdown"

    @pytest.mark.asyncio
    async def test_extracts_h1_as_title_when_no_frontmatter(self, tmp_path: Path) -> None:
        md_file = tmp_path / "doc.md"
        md_file.write_text("# Great Title\n\nSome content here.", encoding="utf-8")
        loader = MarkdownLoader()
        docs = await loader.load(str(md_file))

        assert docs[0].metadata["title"] == "Great Title"

    @pytest.mark.asyncio
    async def test_heading_path_extracted(self, tmp_path: Path) -> None:
        md_file = tmp_path / "doc.md"
        md_file.write_text(
            "# Chapter 1\n\n## Section A\n\n### Subsection I\n\nContent.",
            encoding="utf-8",
        )
        loader = MarkdownLoader()
        docs = await loader.load(str(md_file))

        assert docs[0].metadata["heading_path"] == "Chapter 1 > Section A > Subsection I"

    @pytest.mark.asyncio
    async def test_content_hash_is_sha256_of_raw_text(self, tmp_path: Path) -> None:
        text = "# Hello\n\nContent."
        md_file = tmp_path / "doc.md"
        md_file.write_text(text, encoding="utf-8")
        loader = MarkdownLoader()
        docs = await loader.load(str(md_file))

        assert docs[0].metadata["content_hash"] == _sha256(text.encode("utf-8"))

    @pytest.mark.asyncio
    async def test_frontmatter_stripped_from_body(self, tmp_path: Path) -> None:
        md_file = tmp_path / "doc.md"
        md_file.write_text("---\ntitle: T\n---\nActual body.", encoding="utf-8")
        loader = MarkdownLoader()
        docs = await loader.load(str(md_file))

        assert "---" not in docs[0].get_content()
        assert "Actual body." in docs[0].get_content()


# =============================================================================
# WebLoader
# =============================================================================


class TestWebLoader:
    """Tests for WebLoader."""

    @pytest.mark.asyncio
    async def test_extracts_article_content(self) -> None:
        html = """
        <html>
        <head><title>Page Title</title></head>
        <body>
          <nav>Nav content</nav>
          <article><h1>Article</h1><p>Main content here.</p></article>
          <footer>Footer</footer>
        </body>
        </html>
        """

        mock_response = MagicMock()
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            loader = WebLoader()
            docs = await loader.load("https://example.com/article")

        assert len(docs) == 1
        content = docs[0].get_content()
        assert "Main content here" in content
        # Nav and footer should be stripped
        assert "Nav content" not in content

    @pytest.mark.asyncio
    async def test_metadata_contains_required_fields(self) -> None:
        html = "<html><head><title>Test</title></head><body><p>Content</p></body></html>"

        mock_response = MagicMock()
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            loader = WebLoader()
            docs = await loader.load("https://example.com/page")

        meta = docs[0].metadata
        assert meta["source_type"] == "web"
        assert meta["source_url"] == "https://example.com/page"
        assert meta["content_hash"] is not None
        assert meta["domain"] == "example.com"


# =============================================================================
# NotionLoader
# =============================================================================


class TestNotionLoader:
    """Tests for NotionLoader."""

    @pytest.mark.asyncio
    async def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        loader = NotionLoader()
        with pytest.raises(IngestionError, match="not found"):
            await loader.load(str(tmp_path / "page.html"))

    @pytest.mark.asyncio
    async def test_extracts_title_and_content(self, tmp_path: Path) -> None:
        html = """
        <html><body>
          <h1 class="page-title">My Notion Page</h1>
          <div class="page-body">
            <h2>Section 1</h2>
            <p>Some content in this page.</p>
          </div>
        </body></html>
        """
        notion_file = tmp_path / "page.html"
        notion_file.write_text(html, encoding="utf-8")

        loader = NotionLoader()
        docs = await loader.load(str(notion_file))

        assert len(docs) == 1
        assert docs[0].metadata["title"] == "My Notion Page"
        assert docs[0].metadata["source_type"] == "notion"
        assert "Some content" in docs[0].get_content()


# =============================================================================
# LoaderFactory
# =============================================================================


class TestLoaderFactory:
    """Tests for LoaderFactory."""

    def test_get_pdf_returns_pdf_loader(self) -> None:
        assert isinstance(LoaderFactory.get("pdf"), PDFLoader)

    def test_get_markdown_returns_markdown_loader(self) -> None:
        assert isinstance(LoaderFactory.get("markdown"), MarkdownLoader)
        assert isinstance(LoaderFactory.get("md"), MarkdownLoader)

    def test_get_web_returns_web_loader(self) -> None:
        assert isinstance(LoaderFactory.get("web"), WebLoader)

    def test_get_notion_returns_notion_loader(self) -> None:
        assert isinstance(LoaderFactory.get("notion"), NotionLoader)

    def test_unknown_type_raises_ingestion_error(self) -> None:
        with pytest.raises(IngestionError, match="Unknown source_type"):
            LoaderFactory.get("csv")

    def test_get_for_path_infers_from_extension(self, tmp_path: Path) -> None:
        assert isinstance(LoaderFactory.get_for_path("report.pdf"), PDFLoader)
        assert isinstance(LoaderFactory.get_for_path("notes.md"), MarkdownLoader)
