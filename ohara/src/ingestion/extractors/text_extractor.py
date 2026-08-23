"""
Plain text document extractor.

Reads .txt files, uses the filename as the document title,
and preserves the raw content as-is. Handles empty files.
"""

import os
from datetime import datetime, timezone

from loguru import logger

from src.ingestion.extractors.base import BaseExtractor
from src.models import Document, SourceType


class TextExtractor(BaseExtractor):
    """Extracts content from plain text files."""

    def extract(self, source_path: str) -> Document:
        """Read a plain text file and produce a Document.

        Args:
            source_path: Path to the .txt file.

        Returns:
            Document with raw text content.

        Raises:
            ValueError: If the file is empty or unreadable.
        """
        raw_content = self._read_file(source_path)
        if not raw_content.strip():
            logger.warning("Empty document: {}", source_path)
            raise ValueError(f"Empty document: '{source_path}'")

        title = self._derive_title(source_path)
        last_modified = self._get_last_modified(source_path)

        return Document(
            source_type=SourceType.TEXT,
            source_path=source_path,
            title=title,
            raw_content=raw_content,
            last_modified=last_modified,
        )

    def _read_file(self, source_path: str) -> str:
        """Read and return the full file contents as a string."""
        with open(source_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _derive_title(self, source_path: str) -> str:
        """Derive a title from the filename without its extension."""
        return os.path.splitext(os.path.basename(source_path))[0]

    def _get_last_modified(self, source_path: str) -> datetime:
        """Return the file's last-modified time as a datetime."""
        mtime = os.path.getmtime(source_path)
        return datetime.fromtimestamp(mtime, tz=timezone.utc)
