"""
Extractor factory module.

Provides get_extractor() to obtain the correct extractor
based on document source type.
"""

from src.ingestion.extractors.base import BaseExtractor
from src.ingestion.extractors.markdown_extractor import MarkdownExtractor
from src.ingestion.extractors.pdf_extractor import PdfExtractor
from src.ingestion.extractors.text_extractor import TextExtractor
from src.ingestion.extractors.web_extractor import WebExtractor


def get_extractor(source_type: str) -> BaseExtractor:
    """
    Return the appropriate extractor for the given source type.

    Maps source type strings to their concrete extractor implementations.

    Args:
        source_type: One of 'markdown', 'pdf', 'web', 'text'.

    Returns:
        An instance of the matching BaseExtractor subclass.

    Raises:
        ValueError: If source_type is not recognized.
    """
    extractors = {
        "markdown": MarkdownExtractor,
        "pdf": PdfExtractor,
        "web": WebExtractor,
        "text": TextExtractor,
    }
    if source_type not in extractors:
        raise ValueError(
            f"Unknown source type: {source_type}. "
            f"Supported: {list(extractors.keys())}"
        )
    return extractors[source_type]()
