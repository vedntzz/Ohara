"""
Markdown document extractor.

Parses markdown files, extracts header hierarchy, preserves code blocks,
and derives the title from the first H1 or the filename.
Handles empty files and unicode content.
"""

import os
import re
from datetime import datetime, timezone
from typing import List

from loguru import logger

from src.ingestion.extractors.base import BaseExtractor
from src.models import Document, SourceType


class MarkdownExtractor(BaseExtractor):
    """Extracts content and structure from markdown files."""

    def extract(self, source_path: str) -> Document:
        """Read a markdown file and produce a Document.

        Args:
            source_path: Path to the .md file.

        Returns:
            Document with raw content and header metadata.

        Raises:
            ValueError: If the file is empty or unreadable.
        """
        raw_content = self._read_file(source_path)
        if not raw_content.strip():
            logger.warning("Empty document: {}", source_path)
            raise ValueError(f"Empty document: '{source_path}'")

        title = self._extract_title(raw_content, source_path)
        headers = self._extract_header_hierarchy(raw_content)
        last_modified = self._get_last_modified(source_path)

        return Document(
            source_type=SourceType.MARKDOWN,
            source_path=source_path,
            title=title,
            raw_content=raw_content,
            last_modified=last_modified,
            metadata={"headers": str(headers)},
        )

    def _read_file(self, source_path: str) -> str:
        """Read and return the full file contents as a string."""
        with open(source_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _extract_title(self, content: str, source_path: str) -> str:
        """Extract title from first H1 heading, or fall back to filename."""
        in_code_block = False
        for line in content.split("\n"):
            if line.strip().startswith("```"):
                in_code_block = not in_code_block
                continue
            if not in_code_block and line.startswith("# "):
                return line.lstrip("# ").strip()
        return os.path.splitext(os.path.basename(source_path))[0]

    def _extract_header_hierarchy(self, content: str) -> List[str]:
        """Build a flat list of headers with their depth indicators."""
        headers: List[str] = []
        in_code_block = False
        header_pattern = re.compile(r"^(#{1,6})\s+(.+)$")

        for line in content.split("\n"):
            if line.strip().startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                continue
            match = header_pattern.match(line)
            if match:
                level = len(match.group(1))
                text = match.group(2).strip()
                headers.append(f"h{level}:{text}")
        return headers

    def _get_last_modified(self, source_path: str) -> datetime:
        """Return the file's last-modified time as a datetime."""
        mtime = os.path.getmtime(source_path)
        return datetime.fromtimestamp(mtime, tz=timezone.utc)
