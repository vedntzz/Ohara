"""
PDF document extractor using PyMuPDF (fitz).

Extracts text from all pages, handles corrupt PDFs gracefully,
and derives the title from PDF metadata or the first heading.
"""

import os
from datetime import datetime, timezone
from typing import Optional

from loguru import logger

from src.ingestion.extractors.base import BaseExtractor
from src.models import Document, SourceType


class PdfExtractor(BaseExtractor):
    """Extracts text content from PDF files using PyMuPDF."""

    def extract(self, source_path: str) -> Document:
        """Open a PDF and extract all text content into a Document.

        Handles corrupt or unreadable PDFs by raising a clear error.

        Args:
            source_path: Path to the .pdf file.

        Returns:
            Document with concatenated page text.

        Raises:
            ValueError: If the PDF cannot be opened or has no readable text.
        """
        import fitz

        try:
            doc = fitz.open(source_path)
        except Exception as e:
            logger.error("Failed to open PDF {}: {}", source_path, e)
            raise ValueError(f"Cannot open PDF '{source_path}': {e}") from e

        raw_content = self._extract_all_pages(doc)
        if not raw_content.strip():
            doc.close()
            logger.warning("PDF has no extractable text: {}", source_path)
            raise ValueError(f"PDF has no extractable text: '{source_path}'")

        title = self._extract_title(doc, raw_content, source_path)
        last_modified = self._get_last_modified(source_path)
        page_count = len(doc)
        doc.close()

        return Document(
            source_type=SourceType.PDF,
            source_path=source_path,
            title=title,
            raw_content=raw_content,
            last_modified=last_modified,
            metadata={"page_count": str(page_count)},
        )

    def _extract_all_pages(self, doc) -> str:
        """Extract text from every page and join with double newlines."""
        pages = []
        for page in doc:
            try:
                text = page.get_text("text")
                if text.strip():
                    pages.append(text.strip())
            except Exception as e:
                logger.warning("Failed to extract page {}: {}", page.number, e)
        return "\n\n".join(pages)

    def _extract_title(self, doc, content: str, source_path: str) -> str:
        """Derive the document title from PDF metadata or content."""
        meta_title = self._title_from_metadata(doc)
        if meta_title:
            return meta_title
        return self._title_from_content(content, source_path)

    def _title_from_metadata(self, doc) -> Optional[str]:
        """Return the PDF metadata title if present and non-empty."""
        metadata = doc.metadata
        if metadata and metadata.get("title", "").strip():
            return metadata["title"].strip()
        return None

    def _title_from_content(self, content: str, source_path: str) -> str:
        """Return the first non-empty line, or filename as fallback."""
        for line in content.split("\n"):
            stripped = line.strip()
            if stripped:
                return stripped[:120]
        return os.path.splitext(os.path.basename(source_path))[0]

    def _get_last_modified(self, source_path: str) -> datetime:
        """Return the file's last-modified time as a datetime."""
        mtime = os.path.getmtime(source_path)
        return datetime.fromtimestamp(mtime, tz=timezone.utc)
