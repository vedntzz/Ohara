"""
Header-based semantic chunking strategy for Markdown documents.

Splits content by Markdown headers (# ## ###), preserving the full
section hierarchy in metadata. Handles oversized sections by sub-splitting
with RecursiveChunker and undersized sections by merging with siblings.
"""

import re
from typing import List, Tuple

from src import config
from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.models import Chunk, ChunkMetadata, Document

STRATEGY_NAME = "header_based"
HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


class HeaderBasedChunker(BaseChunker):
    """Splits Markdown docs by headers with hierarchy-aware metadata."""

    def __init__(
        self,
        min_tokens: int = config.MIN_SECTION_TOKENS,
        max_tokens: int = config.MAX_SECTION_TOKENS,
    ) -> None:
        """
        Initialize with section size thresholds.

        Args:
            min_tokens: Sections below this are merged with siblings.
            max_tokens: Sections above this are recursively sub-split.
        """
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.sub_chunker = RecursiveChunker(chunk_size=max_tokens)

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a Markdown document by headers into semantic chunks.

        Parses headers to identify sections, merges small sections,
        splits oversized ones, and attaches hierarchy metadata.

        Args:
            document: The Markdown Document to chunk.

        Returns:
            List of Chunk objects with section_hierarchy in metadata.
        """
        sections = self._parse_sections(document.raw_content)
        sections = self._merge_small_sections(sections)
        sections = self._split_large_sections(sections)
        return self._build_chunks(sections, document)

    def _parse_sections(
        self, content: str
    ) -> List[Tuple[List[str], str]]:
        """
        Parse Markdown into (hierarchy, body) tuples per section.

        Walks through lines, tracking the current header stack.
        Each section gets the full hierarchy path from h1 down.

        Args:
            content: Raw Markdown text.

        Returns:
            List of (section_hierarchy, section_text) tuples.
        """
        lines = content.split("\n")
        sections: List[Tuple[List[str], str]] = []
        hierarchy: List[Tuple[int, str]] = []
        current_lines: List[str] = []

        for line in lines:
            match = HEADER_PATTERN.match(line)
            if match:
                # Save previous section if it has content
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        hier = [h[1] for h in hierarchy]
                        sections.append((hier, body))
                    current_lines = []

                level = len(match.group(1))
                title = match.group(2).strip()
                hierarchy = self._update_hierarchy(
                    hierarchy, level, title
                )
            else:
                current_lines.append(line)

        # Capture trailing section content
        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                hier = [h[1] for h in hierarchy]
                sections.append((hier, body))

        return sections

    def _update_hierarchy(
        self,
        hierarchy: List[Tuple[int, str]],
        level: int,
        title: str,
    ) -> List[Tuple[int, str]]:
        """
        Update the header stack when a new header is encountered.

        Pops headers at the same or deeper level, then pushes the new one.

        Args:
            hierarchy: Current stack of (level, title) tuples.
            level: Depth of the new header (1-6).
            title: Text of the new header.

        Returns:
            Updated hierarchy stack.
        """
        # Remove headers at same or deeper level
        while hierarchy and hierarchy[-1][0] >= level:
            hierarchy.pop()
        hierarchy.append((level, title))
        return hierarchy

    def _merge_small_sections(
        self, sections: List[Tuple[List[str], str]]
    ) -> List[Tuple[List[str], str]]:
        """
        Merge consecutive sections below min_tokens threshold.

        Combines small sibling sections until the merged result
        reaches the minimum token count.

        Args:
            sections: List of (hierarchy, text) tuples.

        Returns:
            List with small sections merged into their next sibling.
        """
        if not sections:
            return sections

        merged: List[Tuple[List[str], str]] = []
        pending_hier, pending_text = sections[0]

        for hier, text in sections[1:]:
            pending_tokens = self._count_tokens(pending_text)
            if pending_tokens < self.min_tokens:
                # Merge with next section
                pending_text = pending_text + "\n\n" + text
                pending_hier = hier
            else:
                merged.append((pending_hier, pending_text))
                pending_hier = hier
                pending_text = text

        merged.append((pending_hier, pending_text))
        return merged

    def _split_large_sections(
        self, sections: List[Tuple[List[str], str]]
    ) -> List[Tuple[List[str], str]]:
        """
        Sub-split sections exceeding max_tokens using RecursiveChunker.

        Creates a temporary Document for each oversized section and
        delegates to the recursive chunker, preserving the hierarchy.

        Args:
            sections: List of (hierarchy, text) tuples.

        Returns:
            List with oversized sections replaced by sub-chunks.
        """
        result: List[Tuple[List[str], str]] = []
        for hier, text in sections:
            if self._count_tokens(text) > self.max_tokens:
                sub_pieces = self._sub_split(text)
                for piece in sub_pieces:
                    result.append((hier, piece))
            else:
                result.append((hier, text))
        return result

    def _sub_split(self, text: str) -> List[str]:
        """
        Split oversized text using recursive paragraph/sentence logic.

        Args:
            text: Text that exceeds max_tokens.

        Returns:
            List of smaller text pieces.
        """
        # Use recursive splitter's internal method directly
        pieces = self.sub_chunker._recursive_split(text, level=0)
        return self.sub_chunker._merge_small_pieces(pieces)

    def _build_chunks(
        self,
        sections: List[Tuple[List[str], str]],
        document: Document,
    ) -> List[Chunk]:
        """
        Convert sections into Chunk objects with hierarchy metadata.

        Args:
            sections: List of (hierarchy, text) tuples.
            document: Source document for metadata.

        Returns:
            List of Chunk objects with section_hierarchy set.
        """
        chunks: List[Chunk] = []
        for idx, (hier, text) in enumerate(sections):
            metadata = ChunkMetadata(
                source_type=document.source_type,
                source_path=document.source_path,
                title=document.title,
                section_hierarchy=hier,
                last_modified=document.last_modified,
                chunk_index=idx,
            )
            chunk = Chunk(
                content=text,
                token_count=self._count_tokens(text),
                source_document_id=document.id,
                chunk_index=idx,
                chunking_strategy=STRATEGY_NAME,
                metadata=metadata,
            )
            chunks.append(chunk)
        return chunks
