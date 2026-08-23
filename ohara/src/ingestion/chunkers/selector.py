# Strategy selector and factory for document chunkers.
import re
from typing import Any, Dict, List
from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.code_aware import CodeAwareChunker
from src.ingestion.chunkers.fixed_size import FixedSizeChunker
from src.ingestion.chunkers.header_based import HeaderBasedChunker
from src.ingestion.chunkers.parent_child import ParentChildChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.ingestion.chunkers.semantic import SemanticChunker
from src.models import Chunk, Document, SourceType

HEADER_PATTERN = re.compile(r"^#{1,6}\s+", re.MULTILINE)
CODE_BLOCK_PATTERN = re.compile(r"```\w*\n.*?```", re.DOTALL)
PARAGRAPH_PATTERN = re.compile(r"\n\n")

# Check if content contains fenced code blocks.
def _has_code_blocks(content: str) -> bool:
    return bool(CODE_BLOCK_PATTERN.search(content))

# Check if content contains Markdown headers.
def _has_headers(content: str) -> bool:
    return bool(HEADER_PATTERN.search(content))

# Check if content has multiple paragraphs.
def _has_paragraphs(content: str) -> bool:
    return len(PARAGRAPH_PATTERN.findall(content)) >= 2

# Instantiate a chunker by strategy name with optional parameters.
def get_chunker_by_name(name: str, **kwargs: Any) -> BaseChunker:
    name_clean = name.lower().replace("-", "_")
    if name_clean in ("fixed", "fixed_size"):
        return FixedSizeChunker(chunk_size=kwargs.get("chunk_size", 512), overlap=kwargs.get("overlap", 50))
    if name_clean == "recursive":
        return RecursiveChunker(chunk_size=kwargs.get("chunk_size", 512), overlap=kwargs.get("overlap", 50))
    if name_clean in ("header", "header_based"):
        return HeaderBasedChunker(min_section_tokens=kwargs.get("min_tokens", 100), max_section_tokens=kwargs.get("max_tokens", 1000))
    if name_clean in ("parent_child", "parentchild"):
        return ParentChildChunker(small_chunk_size=kwargs.get("small_chunk_size", 256), parent_chunk_size=kwargs.get("parent_chunk_size", 1024))
    if name_clean in ("code", "code_aware"):
        return CodeAwareChunker(max_chunk_tokens=kwargs.get("max_tokens", 512))
    if name_clean == "semantic":
        return SemanticChunker(threshold=kwargs.get("threshold", 0.75), max_tokens=kwargs.get("max_tokens", 512))
    return FixedSizeChunker()

# Pick the best chunker for a document based on content inspection.
def select_chunking_strategy(document: Document) -> BaseChunker:
    if document.source_type == SourceType.CODE or _has_code_blocks(document.raw_content):
        return CodeAwareChunker()
    if _has_headers(document.raw_content):
        return HeaderBasedChunker()
    if _has_paragraphs(document.raw_content):
        return RecursiveChunker()
    return FixedSizeChunker()

class AutoChunker(BaseChunker):
    # Chunker that auto-selects strategy per document.
    def chunk(self, document: Document) -> List[Chunk]:
        chunker = select_chunking_strategy(document)
        return chunker.chunk(document)
