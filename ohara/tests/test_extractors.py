"""
Tests for all document extractors.

Validates markdown, text, PDF, and web extractors produce correct
Document objects with expected fields and content.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.extractors import get_extractor
from src.ingestion.extractors.markdown_extractor import MarkdownExtractor
from src.ingestion.extractors.pdf_extractor import PdfExtractor
from src.ingestion.extractors.text_extractor import TextExtractor
from src.ingestion.extractors.web_extractor import WebExtractor
from src.models import SourceType

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")


class TestGetExtractor:
    """Tests for the extractor factory function."""

    def test_returns_markdown_extractor(self) -> None:
        """Factory returns MarkdownExtractor for 'markdown' type."""
        ext = get_extractor("markdown")
        assert isinstance(ext, MarkdownExtractor)

    def test_returns_text_extractor(self) -> None:
        """Factory returns TextExtractor for 'text' type."""
        ext = get_extractor("text")
        assert isinstance(ext, TextExtractor)

    def test_returns_pdf_extractor(self) -> None:
        """Factory returns PdfExtractor for 'pdf' type."""
        ext = get_extractor("pdf")
        assert isinstance(ext, PdfExtractor)

    def test_returns_web_extractor(self) -> None:
        """Factory returns WebExtractor for 'web' type."""
        ext = get_extractor("web")
        assert isinstance(ext, WebExtractor)

    def test_raises_on_unknown_type(self) -> None:
        """Factory raises ValueError for unsupported source types."""
        with pytest.raises(ValueError, match="Unknown source type"):
            get_extractor("csv")


class TestMarkdownExtractor:
    """Tests for the MarkdownExtractor."""

    def test_extracts_title_from_h1(self) -> None:
        """Title is extracted from the first H1 heading."""
        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        doc = MarkdownExtractor().extract(path)
        assert doc.title == "Authentication Architecture"

    def test_source_type_is_markdown(self) -> None:
        """Source type is set to MARKDOWN."""
        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        doc = MarkdownExtractor().extract(path)
        assert doc.source_type == SourceType.MARKDOWN

    def test_raw_content_contains_text(self) -> None:
        """Raw content includes the full document text."""
        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        doc = MarkdownExtractor().extract(path)
        assert "JWT-based authentication" in doc.raw_content

    def test_headers_in_metadata(self) -> None:
        """Header hierarchy is captured in metadata."""
        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        doc = MarkdownExtractor().extract(path)
        assert "h1:Authentication Architecture" in doc.metadata["headers"]
        assert "h2:Overview" in doc.metadata["headers"]

    def test_source_path_preserved(self) -> None:
        """Source path matches the input path."""
        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        doc = MarkdownExtractor().extract(path)
        assert doc.source_path == path

    def test_has_valid_id(self) -> None:
        """Document gets a UUID id assigned."""
        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        doc = MarkdownExtractor().extract(path)
        assert len(doc.id) == 36  # UUID format


class TestTextExtractor:
    """Tests for the TextExtractor."""

    def test_extracts_title_from_filename(self) -> None:
        """Title is derived from the filename without extension."""
        path = os.path.join(SAMPLE_DIR, "deployment_guide.txt")
        doc = TextExtractor().extract(path)
        assert doc.title == "deployment_guide"

    def test_source_type_is_text(self) -> None:
        """Source type is set to TEXT."""
        path = os.path.join(SAMPLE_DIR, "deployment_guide.txt")
        doc = TextExtractor().extract(path)
        assert doc.source_type == SourceType.TEXT

    def test_raw_content_preserved(self) -> None:
        """Raw content matches the file contents."""
        path = os.path.join(SAMPLE_DIR, "deployment_guide.txt")
        doc = TextExtractor().extract(path)
        assert "Deployment Guide" in doc.raw_content
        assert "Docker" in doc.raw_content

    def test_last_modified_is_set(self) -> None:
        """Last modified timestamp is populated."""
        path = os.path.join(SAMPLE_DIR, "deployment_guide.txt")
        doc = TextExtractor().extract(path)
        assert doc.last_modified is not None


class TestPdfExtractor:
    """Tests for the PdfExtractor using a mock PDF."""

    def test_extracts_pdf_content(self, tmp_path: str) -> None:
        """PDF extractor reads text from all pages."""
        import fitz
        pdf_path = os.path.join(tmp_path, "test.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Test PDF Title\nSome content here.")
        doc.save(pdf_path)
        doc.close()

        result = PdfExtractor().extract(pdf_path)
        assert "Test PDF Title" in result.raw_content
        assert "Some content here" in result.raw_content
        assert result.source_type == SourceType.PDF

    def test_title_from_content_fallback(self, tmp_path: str) -> None:
        """Title falls back to first line when no metadata title."""
        import fitz
        pdf_path = os.path.join(tmp_path, "notitle.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "First Line Title")
        doc.save(pdf_path)
        doc.close()

        result = PdfExtractor().extract(pdf_path)
        assert result.title == "First Line Title"

    def test_page_count_in_metadata(self, tmp_path: str) -> None:
        """Page count is stored in metadata."""
        import fitz
        pdf_path = os.path.join(tmp_path, "multi.pdf")
        doc = fitz.open()
        doc.new_page()
        doc.new_page()
        page = doc[0]
        page.insert_text((72, 72), "Page one")
        page2 = doc[1]
        page2.insert_text((72, 72), "Page two")
        doc.save(pdf_path)
        doc.close()

        result = PdfExtractor().extract(pdf_path)
        assert result.metadata["page_count"] == "2"


class TestWebExtractor:
    """Tests for the WebExtractor using mocked HTTP responses."""

    def _mock_response(
        self, html: str, headers: dict = None
    ) -> MagicMock:
        """Create a mock requests.Response with given HTML."""
        mock = MagicMock()
        mock.text = html
        mock.headers = headers or {"Content-Type": "text/html"}
        mock.raise_for_status = MagicMock()
        return mock

    @patch("src.ingestion.extractors.web_extractor.requests.get")
    def test_extracts_title_from_title_tag(self, mock_get: MagicMock) -> None:
        """Title is extracted from the <title> tag."""
        html = "<html><head><title>My Page</title></head><body><p>Content</p></body></html>"
        mock_get.return_value = self._mock_response(html)

        doc = WebExtractor().extract("https://example.com")
        assert doc.title == "My Page"

    @patch("src.ingestion.extractors.web_extractor.requests.get")
    def test_strips_nav_and_footer(self, mock_get: MagicMock) -> None:
        """Navigation and footer elements are removed from content."""
        html = """
        <html><body>
            <nav>Navigation links</nav>
            <main><p>Main content here</p></main>
            <footer>Footer stuff</footer>
        </body></html>
        """
        mock_get.return_value = self._mock_response(html)

        doc = WebExtractor().extract("https://example.com")
        assert "Main content here" in doc.raw_content
        assert "Navigation links" not in doc.raw_content
        assert "Footer stuff" not in doc.raw_content

    @patch("src.ingestion.extractors.web_extractor.requests.get")
    def test_source_type_is_web(self, mock_get: MagicMock) -> None:
        """Source type is set to WEB."""
        html = "<html><body><p>Test</p></body></html>"
        mock_get.return_value = self._mock_response(html)

        doc = WebExtractor().extract("https://example.com")
        assert doc.source_type == SourceType.WEB

    @patch("src.ingestion.extractors.web_extractor.requests.get")
    def test_falls_back_to_h1_title(self, mock_get: MagicMock) -> None:
        """Title falls back to <h1> when no <title> tag exists."""
        html = "<html><body><h1>Heading Title</h1><p>Body</p></body></html>"
        mock_get.return_value = self._mock_response(html)

        doc = WebExtractor().extract("https://example.com")
        assert doc.title == "Heading Title"

    @patch("src.ingestion.extractors.web_extractor.requests.get")
    def test_last_modified_from_header(self, mock_get: MagicMock) -> None:
        """Last-modified is parsed from HTTP headers when present."""
        html = "<html><body><p>Test</p></body></html>"
        headers = {
            "Content-Type": "text/html",
            "Last-Modified": "Sun, 15 Mar 2026 10:00:00 GMT",
        }
        mock_get.return_value = self._mock_response(html, headers)

        doc = WebExtractor().extract("https://example.com")
        assert doc.last_modified.year == 2026
