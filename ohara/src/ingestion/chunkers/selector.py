"""
Auto-selector for chunking strategies.

Inspects document content and source type to pick the best chunker.
Prefers code-aware for code files or docs with code blocks,
header-based for structured Markdown, recursive for paragraphed text,
and fixed-size as the baseline fallback.
"""

import re
from typing import List

from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.code_aware import CodeAwareChunker
from src.ingestion.chunkers.fixed_size import FixedSizeChunker
from src.ingestion.chunkers.header_based import HeaderBasedChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.models import Chunk, Document, SourceType

HEADER_PATTERN = re.compile(r"^#{1,6}\s+", re.MULTILINE)
CODE_BLOCK_PATTERN = re.compile(r"```\w*\n.*?```", re.DOTALL)
PARAGRAPH_PATTERN = re.compile(r"\n\n")


def _has_code_blocks(content: str) -> bool:
    """Check if content contains fenced code blocks."""
    return bool(CODE_BLOCK_PATTERN.search(content))


def _has_headers(content: str) -> bool:
    """Check if content contains Markdown headers."""
    return bool(HEADER_PATTERN.search(content))


def _has_paragraphs(content: str) -> bool:
    """Check if content has multiple paragraphs."""
    return len(PARAGRAPH_PATTERN.findall(content)) >= 2


def select_chunking_strategy(document: Document) -> BaseChunker:
    """
    Pick the best chunker for a document based on its content.

    Args:
        document: The Document to analyze.

    Returns:
        An instantiated BaseChunker subclass.
    """
    if document.source_type == SourceType.CODE:
        return CodeAwareChunker()
    if _has_code_blocks(document.raw_content):
        return CodeAwareChunker()
    if _has_headers(document.raw_content):
        return HeaderBasedChunker()
    if _has_paragraphs(document.raw_content):
        return RecursiveChunker()
    return FixedSizeChunker()


class AutoChunker(BaseChunker):
    """Chunker that auto-selects strategy per document."""

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Chunk a document using the auto-selected strategy.

        Args:
            document: The Document to chunk.

        Returns:
            List of Chunk objects from the chosen strategy.
        """
        chunker = select_chunking_strategy(document)
        return chunker.chunk(document)
