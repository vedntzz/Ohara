"""
Ingestion pipeline orchestration.

Coordinates the full flow: extract → auto-select chunker → chunk →
embed → store in both ChromaDB and BM25 index. Handles duplicate
detection via content hashing and auto-truncation of long documents.
"""

import hashlib
import os
import time
from typing import Dict, List, Set

from loguru import logger

from src import config
from src.ingestion.chunkers.selector import select_chunking_strategy
from src.ingestion.extractors import get_extractor
from src.models import Chunk, Document
from src.storage.bm25_store import BM25Store
from src.storage.embedder import embed_batch
from src.storage.vector_store import VectorStore

EXT_TO_SOURCE = {
    ".md": "markdown",
    ".txt": "text",
    ".pdf": "pdf",
    ".py": "code",
    ".js": "code",
}

_ingested_hashes: Set[str] = set()


def _detect_source_type(path: str) -> str:
    """Detect document source type from file extension."""
    ext = os.path.splitext(path)[1].lower()
    return EXT_TO_SOURCE.get(ext, "text")


def _content_hash(content: str) -> str:
    """Compute SHA-256 hash of document content for dedup."""
    return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()


def _count_tokens(text: str) -> int:
    """Estimate token count using whitespace-split / 0.75 approximation."""
    return int(len(text.split()) / 0.75)


def _truncate_if_needed(document: Document) -> Document:
    """Auto-truncate documents exceeding MAX_DOCUMENT_TOKENS with a warning."""
    token_count = _count_tokens(document.raw_content)
    max_tokens = config.MAX_DOCUMENT_TOKENS

    if token_count <= max_tokens:
        return document

    logger.warning(
        "Document {} has ~{} tokens (max {}), truncating",
        document.source_path, token_count, max_tokens,
    )
    words = document.raw_content.split()
    max_words = int(max_tokens * 0.75)
    document.raw_content = " ".join(words[:max_words])
    return document


def _embed_chunks(chunks: List[Chunk]) -> List[Chunk]:
    """Generate and attach embeddings for all chunks."""
    texts = [c.content for c in chunks]
    embeddings = embed_batch(texts)
    for chunk, emb in zip(chunks, embeddings):
        chunk.embedding = emb
    return chunks


def ingest_file(
    source_path: str,
    vector_store: VectorStore,
    bm25_store: BM25Store,
    source_type: str = "",
) -> Dict:
    """Ingest a single file through the full pipeline.

    Detects duplicates by content hash and skips re-ingestion.
    Auto-truncates documents exceeding MAX_DOCUMENT_TOKENS.

    Args:
        source_path: Path to the file to ingest.
        vector_store: VectorStore instance for embeddings.
        bm25_store: BM25Store instance for keyword search.
        source_type: Override source type (auto-detected if empty).

    Returns:
        Dict with filename, strategy used, chunk count, and skipped flag.
    """
    t_start = time.time()

    # Detect source type
    if not source_type:
        source_type = _detect_source_type(source_path)

    # Extract
    t_extract = time.time()
    extractor_type = "text" if source_type == "code" else source_type
    extractor = get_extractor(extractor_type)
    document = extractor.extract(source_path)

    if source_type == "code":
        from src.models import SourceType
        document.source_type = SourceType.CODE

    logger.info("Extracted {} in {:.2f}s", source_path, time.time() - t_extract)

    # Duplicate detection
    doc_hash = _content_hash(document.raw_content)
    if doc_hash in _ingested_hashes:
        logger.info("Skipping duplicate document: {}", source_path)
        return {
            "filename": os.path.basename(source_path),
            "strategy": "skipped",
            "chunk_count": 0,
            "time_seconds": round(time.time() - t_start, 2),
            "skipped": True,
        }
    _ingested_hashes.add(doc_hash)

    # Truncate if needed
    document = _truncate_if_needed(document)

    # Chunk
    t_chunk = time.time()
    chunker = select_chunking_strategy(document)
    strategy_name = chunker.__class__.__name__
    chunks = chunker.chunk(document)
    logger.info(
        "Chunked with {}: {} chunks in {:.2f}s",
        strategy_name, len(chunks), time.time() - t_chunk,
    )

    # Embed
    t_embed = time.time()
    chunks = _embed_chunks(chunks)
    logger.info("Embedded {} chunks in {:.2f}s", len(chunks), time.time() - t_embed)

    # Store
    t_store = time.time()
    vector_store.add_chunks(chunks)
    bm25_store.add_chunks(chunks)
    logger.info("Stored in {:.2f}s", time.time() - t_store)

    total_time = time.time() - t_start
    logger.info("Ingested {}: {} chunks in {:.2f}s total", source_path, len(chunks), total_time)

    return {
        "filename": os.path.basename(source_path),
        "strategy": strategy_name,
        "chunk_count": len(chunks),
        "time_seconds": round(total_time, 2),
        "skipped": False,
    }


def ingest_directory(
    dir_path: str,
    vector_store: VectorStore,
    bm25_store: BM25Store,
) -> Dict:
    """Walk a directory and ingest all supported files.

    Args:
        dir_path: Root directory to walk.
        vector_store: VectorStore instance.
        bm25_store: BM25Store instance.

    Returns:
        Summary dict with docs_processed, total_chunks, and per_doc details.
    """
    t_start = time.time()
    per_doc: List[Dict] = []
    total_chunks = 0

    for root, _dirs, files in os.walk(dir_path):
        for filename in sorted(files):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in EXT_TO_SOURCE:
                continue

            filepath = os.path.join(root, filename)
            try:
                result = ingest_file(filepath, vector_store, bm25_store)
                per_doc.append(result)
                total_chunks += result["chunk_count"]
            except Exception:
                logger.exception("Failed to ingest {}", filepath)

    total_time = time.time() - t_start
    logger.info(
        "Directory ingestion complete: {} docs, {} chunks in {:.2f}s",
        len(per_doc), total_chunks, total_time,
    )

    return {
        "docs_processed": len(per_doc),
        "total_chunks": total_chunks,
        "time_seconds": round(total_time, 2),
        "per_doc": per_doc,
    }


def reset_ingestion_cache() -> None:
    """Clear the duplicate detection cache (useful for testing)."""
    global _ingested_hashes
    _ingested_hashes = set()
