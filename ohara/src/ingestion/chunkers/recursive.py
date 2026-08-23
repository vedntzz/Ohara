"""
Recursive character splitting chunking strategy.

Splits text hierarchically: first by paragraphs, then by sentences,
then by words. Tries to keep chunks at the target size while respecting
natural text boundaries.
"""

import re
from typing import List

from src import config
from src.ingestion.chunkers.base import BaseChunker
from src.models import Chunk, ChunkMetadata, Document

STRATEGY_NAME = "recursive"

# Ordered from coarsest to finest split boundary
PARAGRAPH_SEP = "\n\n"
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")
WORD_SEP = " "


class RecursiveChunker(BaseChunker):
    """Splits documents recursively by paragraph, sentence, then word."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE_TOKENS,
        overlap: int = config.CHUNK_OVERLAP,
    ) -> None:
        """
        Initialize with target chunk size and overlap.

        Args:
            chunk_size: Target number of tokens per chunk.
            overlap: Number of overlapping tokens between chunks.
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split document using recursive boundary detection.

        First splits by paragraphs, then merges small fragments or
        recursively splits oversized ones by sentences and words.

        Args:
            document: The Document to chunk.

        Returns:
            List of Chunk objects respecting natural boundaries.
        """
        text_pieces = self._recursive_split(
            document.raw_content, level=0
        )
        merged = self._merge_small_pieces(text_pieces)
        return self._build_chunks(merged, document)

    def _recursive_split(self, text: str, level: int) -> List[str]:
        """
        Recursively split text at progressively finer boundaries.

        Level 0 = paragraphs, level 1 = sentences, level 2 = words.
        If a piece fits within chunk_size, it's kept as-is.

        Args:
            text: The text to split.
            level: Current split hierarchy level (0-2).

        Returns:
            List of text pieces, each at or below chunk_size tokens.
        """
        if self._count_tokens(text) <= self.chunk_size:
            return [text]

        pieces = self._split_at_level(text, level)

        # If we couldn't split further, return as-is (oversized)
        if len(pieces) <= 1 and level >= 2:
            return [text]

        # If splitting didn't help, try next level
        if len(pieces) <= 1:
            return self._recursive_split(text, level + 1)

        result: List[str] = []
        for piece in pieces:
            if self._count_tokens(piece) <= self.chunk_size:
                result.append(piece)
            else:
                result.extend(
                    self._recursive_split(piece, level + 1)
                )
        return result

    def _split_at_level(self, text: str, level: int) -> List[str]:
        """
        Split text using the separator for the given level.

        Args:
            text: Text to split.
            level: 0=paragraph, 1=sentence, 2=word.

        Returns:
            List of non-empty text pieces.
        """
        if level == 0:
            parts = text.split(PARAGRAPH_SEP)
        elif level == 1:
            parts = SENTENCE_PATTERN.split(text)
        else:
            parts = text.split(WORD_SEP)
        return [p.strip() for p in parts if p.strip()]

    def _merge_small_pieces(self, pieces: List[str]) -> List[str]:
        """
        Merge consecutive small pieces to approach target chunk size.

        Greedily accumulates pieces until adding the next one would
        exceed chunk_size, then starts a new chunk.

        Args:
            pieces: List of text pieces from recursive splitting.

        Returns:
            List of merged text chunks.
        """
        merged: List[str] = []
        current_parts: List[str] = []
        current_tokens = 0

        for piece in pieces:
            piece_tokens = self._count_tokens(piece)
            if current_tokens + piece_tokens > self.chunk_size and current_parts:
                merged.append("\n\n".join(current_parts))
                # Keep overlap by retaining the last piece
                if self.overlap > 0 and current_parts:
                    last = current_parts[-1]
                    current_parts = [last]
                    current_tokens = self._count_tokens(last)
                else:
                    current_parts = []
                    current_tokens = 0
            current_parts.append(piece)
            current_tokens += piece_tokens

        if current_parts:
            merged.append("\n\n".join(current_parts))
        return merged

    def _build_chunks(
        self, texts: List[str], document: Document
    ) -> List[Chunk]:
        """
        Convert merged text pieces into Chunk objects.

        Args:
            texts: List of final chunk texts.
            document: Source document for metadata.

        Returns:
            List of Chunk objects with sequential indices.
        """
        chunks: List[Chunk] = []
        for idx, text in enumerate(texts):
            metadata = ChunkMetadata(
                source_type=document.source_type,
                source_path=document.source_path,
                title=document.title,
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
