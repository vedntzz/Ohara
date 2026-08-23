"""
Pydantic models used across the Ohara application.

Defines core data structures for documents, chunks, retrieval results,
generated answers, citations, and query responses.
"""

import uuid
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    """Supported document source types."""
    MARKDOWN = "markdown"
    PDF = "pdf"
    WEB = "web"
    TEXT = "text"
    CODE = "code"


class Document(BaseModel):
    """Represents an ingested document before chunking."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_type: SourceType
    source_path: str
    title: str
    raw_content: str
    last_modified: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, str] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    """Metadata attached to each chunk for provenance tracking."""
    source_type: SourceType
    source_path: str
    title: str
    section_hierarchy: List[str] = Field(default_factory=list)
    last_modified: datetime
    chunk_index: int
    parent_chunk_id: Optional[str] = None
    is_parent: bool = False


class Chunk(BaseModel):
    """A text chunk produced by a chunking strategy."""
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    token_count: int
    source_document_id: str
    chunk_index: int
    chunking_strategy: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None


class RetrievalResult(BaseModel):
    """A chunk returned by a retrieval method with its score."""
    chunk: Chunk
    score: float
    retrieval_method: str


class Citation(BaseModel):
    """Links a claim in the generated answer to its source chunk."""
    claim_text: str
    chunk_id: str
    source_path: str
    section_hierarchy: List[str] = Field(default_factory=list)


class GeneratedAnswer(BaseModel):
    """LLM-generated answer with faithfulness metadata."""
    answer_text: str
    citations: List[Citation] = Field(default_factory=list)
    confidence: str
    faithfulness_score: float
    flagged_claims: List[str] = Field(default_factory=list)
    staleness_warning: Optional[str] = None


class QueryResponse(BaseModel):
    """Top-level response returned to the API caller."""
    answer: Optional[GeneratedAnswer] = None
    raw_chunks: List[RetrievalResult] = Field(default_factory=list)
    query: str
    retrieval_time_ms: float
    generation_time_ms: float
