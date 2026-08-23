"""
Day 1 verification script.

Extracts all docs from sample_docs/, chunks each with all 3 available
chunkers, and prints per-doc stats, totals, and sample chunks.
"""

import os
import sys
from typing import Dict, List, Tuple

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.chunkers.fixed_size import FixedSizeChunker
from src.ingestion.chunkers.header_based import HeaderBasedChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.ingestion.extractors import get_extractor
from src.models import Chunk, Document

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")

# Map file extensions to extractor source types
EXT_TO_SOURCE = {
    ".md": "markdown",
    ".txt": "text",
    ".pdf": "pdf",
}

CHUNKERS = {
    "fixed_size": FixedSizeChunker(chunk_size=50, overlap=10),
    "recursive": RecursiveChunker(chunk_size=50, overlap=10),
    "header_based": HeaderBasedChunker(min_tokens=5, max_tokens=200),
}


def discover_files(directory: str) -> List[str]:
    """Find all supported files in the sample docs directory."""
    files = []
    for name in sorted(os.listdir(directory)):
        ext = os.path.splitext(name)[1].lower()
        if ext in EXT_TO_SOURCE:
            files.append(os.path.join(directory, name))
    return files


def extract_document(filepath: str) -> Tuple[str, Document]:
    """Extract a document using the appropriate extractor."""
    ext = os.path.splitext(filepath)[1].lower()
    source_type = EXT_TO_SOURCE[ext]
    extractor = get_extractor(source_type)
    doc = extractor.extract(filepath)
    return source_type, doc


def chunk_document(
    doc: Document,
) -> Dict[str, List[Chunk]]:
    """Run all chunkers on a document and return results by strategy."""
    results = {}
    for name, chunker in CHUNKERS.items():
        results[name] = chunker.chunk(doc)
    return results


def avg_tokens(chunks: List[Chunk]) -> float:
    """Compute average token count across chunks."""
    if not chunks:
        return 0.0
    return sum(c.token_count for c in chunks) / len(chunks)


def print_separator() -> None:
    """Print a visual separator line."""
    print("=" * 70)


def print_doc_stats(
    filename: str,
    source_type: str,
    chunk_results: Dict[str, List[Chunk]],
) -> None:
    """Print per-document extraction and chunking stats."""
    print(f"\n  File: {filename}")
    print(f"  Extractor: {source_type}")
    for strategy, chunks in chunk_results.items():
        avg = avg_tokens(chunks)
        print(
            f"    {strategy:15s} -> "
            f"{len(chunks):3d} chunks, "
            f"avg {avg:.1f} tokens"
        )


def print_totals(
    all_results: List[Dict[str, List[Chunk]]],
) -> None:
    """Print aggregate stats across all documents and strategies."""
    print_separator()
    print("TOTAL STATS")
    print_separator()

    for strategy in CHUNKERS:
        total_chunks = 0
        total_tokens = 0
        for result in all_results:
            chunks = result[strategy]
            total_chunks += len(chunks)
            total_tokens += sum(c.token_count for c in chunks)
        avg = total_tokens / total_chunks if total_chunks else 0
        print(
            f"  {strategy:15s}: "
            f"{total_chunks:3d} total chunks, "
            f"avg {avg:.1f} tokens"
        )


def print_sample_chunk(strategy: str, chunk: Chunk) -> None:
    """Print a single sample chunk with its full metadata."""
    print(f"\n  [{strategy}] Chunk #{chunk.chunk_index}")
    print(f"  Token count: {chunk.token_count}")
    print(f"  Strategy: {chunk.chunking_strategy}")
    print(f"  Source doc ID: {chunk.source_document_id[:8]}...")
    meta = chunk.metadata
    print(f"  Metadata:")
    print(f"    source_type: {meta.source_type.value}")
    print(f"    source_path: {meta.source_path}")
    print(f"    title: {meta.title}")
    print(f"    section_hierarchy: {meta.section_hierarchy}")
    print(f"    last_modified: {meta.last_modified}")
    print(f"    chunk_index: {meta.chunk_index}")
    print(f"    parent_chunk_id: {meta.parent_chunk_id}")
    content_preview = chunk.content[:200]
    if len(chunk.content) > 200:
        content_preview += "..."
    print(f"  Content: {content_preview}")


def print_sample_chunks(
    all_results: List[Dict[str, List[Chunk]]],
) -> None:
    """Print one sample chunk per strategy from the first document."""
    print_separator()
    print("SAMPLE CHUNKS (from first document)")
    print_separator()

    first = all_results[0]
    for strategy, chunks in first.items():
        if chunks:
            print_sample_chunk(strategy, chunks[0])


def main() -> None:
    """Run the full Day 1 verification pipeline."""
    files = discover_files(SAMPLE_DIR)
    if not files:
        print("No supported files found in sample_docs/")
        return

    print_separator()
    print("DAY 1 VERIFICATION — Extractors + Chunkers")
    print_separator()
    print(f"Found {len(files)} document(s) in sample_docs/")

    all_results: List[Dict[str, List[Chunk]]] = []

    for filepath in files:
        filename = os.path.basename(filepath)
        source_type, doc = extract_document(filepath)
        chunk_results = chunk_document(doc)
        all_results.append(chunk_results)
        print_doc_stats(filename, source_type, chunk_results)

    print_totals(all_results)
    print_sample_chunks(all_results)

    print_separator()
    print("Day 1 verification complete.")
    print_separator()


if __name__ == "__main__":
    main()
