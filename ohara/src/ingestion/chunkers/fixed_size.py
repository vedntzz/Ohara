"""
Fixed-size token chunking strategy.

Splits text into chunks of a fixed token count with configurable overlap.
This is the baseline fallback for unstructured text — it may split
mid-sentence, which is expected for this simple strategy.
"""

from typing import List

from src import config
from src.ingestion.chunkers.base import BaseChunker
from src.models import Chunk, ChunkMetadata, Document

STRATEGY_NAME = "fixed_size"


class FixedSizeChunker(BaseChunker):
    """Splits documents into fixed-size token windows with overlap."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE_TOKENS,
        overlap: int = config.CHUNK_OVERLAP,
    ) -> None:
        """
        Initialize with target chunk size and overlap in tokens.

        Args:
            chunk_size: Target number of tokens per chunk.
            overlap: Number of overlapping tokens between consecutive chunks.
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split document text into fixed-size token windows.

        Walks through the word list with a sliding window, stepping
        by (chunk_size - overlap) words each iteration.

        Args:
            document: The Document to chunk.

        Returns:
            List of Chunk objects with sequential indices.
        """
        words = document.raw_content.split()
        if not words:
            return []

        windows = self._create_windows(words)
        return self._build_chunks(windows, document)

    def _create_windows(self, words: List[str]) -> List[str]:
        """
        Slide a fixed-size window over the word list.

        Converts token counts to approximate word counts (tokens * 0.75)
        for the window and step sizes.

        Args:
            words: The full list of words from the document.

        Returns:
            List of text strings, one per window.
        """
        # Convert token targets to word counts (inverse of _count_tokens)
        window_words = max(1, int(self.chunk_size * 0.75))
        step_words = max(1, int((self.chunk_size - self.overlap) * 0.75))

        windows: List[str] = []
        start = 0
        while start < len(words):
            end = min(start + window_words, len(words))
            window_text = " ".join(words[start:end])
            windows.append(window_text)
            start += step_words
        return windows

    def _build_chunks(
        self, windows: List[str], document: Document
    ) -> List[Chunk]:
        """
        Convert text windows into Chunk objects with metadata.

        Args:
            windows: List of text strings from sliding window.
            document: Source document for metadata.

        Returns:
            List of Chunk objects.
        """
        chunks: List[Chunk] = []
        for idx, text in enumerate(windows):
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
