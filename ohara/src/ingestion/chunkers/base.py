"""
Abstract base class for all chunking strategies.

Every chunker must implement the chunk() method that takes a Document
and returns a list of Chunk objects. Provides shared token counting.
"""

from abc import ABC, abstractmethod
from typing import List

from src.models import Chunk, Document


class BaseChunker(ABC):
    """Base interface for document chunking strategies."""

    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a document into chunks.

        Args:
            document: The Document to chunk.

        Returns:
            A list of Chunk objects with metadata and token counts.
        """
        ...

    def _count_tokens(self, text: str) -> int:
        """
        Approximate token count using whitespace split with 0.75 ratio.

        Uses word count * 1.33 as a rough approximation of subword
        tokenizer output, avoiding a tiktoken dependency.

        Args:
            text: The text to count tokens for.

        Returns:
            Estimated token count.
        """
        word_count = len(text.split())
        return max(1, int(word_count / 0.75))
