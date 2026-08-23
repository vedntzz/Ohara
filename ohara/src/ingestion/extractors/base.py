"""
Abstract base class for all document extractors.

Every extractor must implement the extract() method that reads
a source and returns a Document model.
"""

from abc import ABC, abstractmethod

from src.models import Document


class BaseExtractor(ABC):
    """Base interface for document extractors."""

    @abstractmethod
    def extract(self, source_path: str) -> Document:
        """
        Extract content from a source and return a Document.

        Args:
            source_path: File path or URL to extract from.

        Returns:
            A Document containing the extracted raw content and metadata.
        """
        ...
