"""
API route definitions for Ohara.

Provides endpoints for document ingestion, search, retrieval
comparison, and health checks. Validates inputs and returns
helpful error messages.
"""

import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from src.ingestion.pipeline import ingest_directory, ingest_file
from src.models import QueryResponse, RetrievalResult
from src.query_pipeline import QueryPipeline
from src.retrieval.pipeline import RetrievalPipeline
from src.storage.bm25_store import BM25Store
from src.storage.vector_store import VectorStore

router = APIRouter()

_vector_store: Optional[VectorStore] = None
_bm25_store: Optional[BM25Store] = None


# --- Request / Response Models ---


class IngestRequest(BaseModel):
    """Request body for single-file ingestion."""
    source_path: str
    source_type: str = ""


class IngestResponse(BaseModel):
    """Response for single-file ingestion."""
    doc_id: str
    chunks_created: int
    strategy_used: str


class DirectoryIngestRequest(BaseModel):
    """Request body for directory ingestion."""
    directory_path: str


class DirectoryIngestResponse(BaseModel):
    """Response for directory ingestion."""
    docs_processed: int
    total_chunks: int
    per_doc_stats: List[Dict[str, Any]]


class SearchRequest(BaseModel):
    """Request body for search queries."""
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


class CompareResponse(BaseModel):
    """Response for retrieval comparison."""
    bm25: List[Dict[str, Any]]
    vector: List[Dict[str, Any]]
    hybrid: List[Dict[str, Any]]
    reranked: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Response for health check."""
    status: str
    docs_count: int
    chunks_count: int
    index_ready: bool


# --- Store helpers ---


def _get_stores():
    """Get or initialize the global vector and BM25 stores."""
    global _vector_store, _bm25_store
    if _vector_store is None:
        _vector_store = VectorStore()
    if _bm25_store is None:
        _bm25_store = BM25Store()
    return _vector_store, _bm25_store


def _result_to_dict(r: RetrievalResult) -> Dict[str, Any]:
    """Convert a RetrievalResult to a JSON-serializable dict."""
    return {
        "chunk_id": r.chunk.chunk_id,
        "content": r.chunk.content,
        "score": round(r.score, 4),
        "retrieval_method": r.retrieval_method,
        "source_path": r.chunk.metadata.source_path,
        "title": r.chunk.metadata.title,
        "section_hierarchy": r.chunk.metadata.section_hierarchy,
        "token_count": r.chunk.token_count,
    }


# --- Endpoints ---


@router.post("/ingest", response_model=IngestResponse)
async def ingest_single(req: IngestRequest) -> IngestResponse:
    """Ingest a single file into the search index."""
    if not os.path.isfile(req.source_path):
        raise HTTPException(404, f"File not found: {req.source_path}")

    vs, bm25 = _get_stores()
    try:
        result = ingest_file(req.source_path, vs, bm25, req.source_type)
    except ValueError as e:
        raise HTTPException(400, str(e))

    return IngestResponse(
        doc_id=result["filename"],
        chunks_created=result["chunk_count"],
        strategy_used=result["strategy"],
    )


@router.post("/ingest/directory", response_model=DirectoryIngestResponse)
async def ingest_dir(req: DirectoryIngestRequest) -> DirectoryIngestResponse:
    """Ingest all supported files in a directory."""
    if not os.path.isdir(req.directory_path):
        raise HTTPException(404, f"Directory not found: {req.directory_path}")

    vs, bm25 = _get_stores()
    result = ingest_directory(req.directory_path, vs, bm25)

    return DirectoryIngestResponse(
        docs_processed=result["docs_processed"],
        total_chunks=result["total_chunks"],
        per_doc_stats=result["per_doc"],
    )


@router.post("/search")
async def search(req: SearchRequest) -> QueryResponse:
    """Run a full search query with generation and citations."""
    if not req.query or not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    vs, bm25 = _get_stores()
    if vs.collection.count() == 0:
        raise HTTPException(400, "No documents ingested yet")

    try:
        pipeline = QueryPipeline(vs, bm25)
        return pipeline.query(req.query)
    except Exception as e:
        logger.error("Search pipeline error: {}", e)
        raise HTTPException(500, f"Search failed: {e}")


@router.post("/search/compare", response_model=CompareResponse)
async def search_compare(req: SearchRequest) -> CompareResponse:
    """Compare all 4 retrieval methods side by side."""
    if not req.query or not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    vs, bm25 = _get_stores()
    if vs.collection.count() == 0:
        raise HTTPException(400, "No documents ingested yet")

    retrieval = RetrievalPipeline(vs, bm25)
    comparison = retrieval.retrieve_compare(req.query)

    return CompareResponse(
        bm25=[_result_to_dict(r) for r in comparison["bm25"]["results"]],
        vector=[_result_to_dict(r) for r in comparison["vector"]["results"]],
        hybrid=[_result_to_dict(r) for r in comparison["hybrid"]["results"]],
        reranked=[_result_to_dict(r) for r in comparison["full"]["results"]],
    )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Check system health and index status."""
    vs, bm25 = _get_stores()
    chunks_count = vs.collection.count()
    bm25_count = bm25.get_chunk_count()

    return HealthResponse(
        status="healthy",
        docs_count=bm25_count,
        chunks_count=chunks_count,
        index_ready=chunks_count > 0,
    )
