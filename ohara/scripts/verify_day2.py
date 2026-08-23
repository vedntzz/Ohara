"""
Day 2 verification script.

Runs the full ingestion pipeline on sample_docs/, prints storage stats
and chunking strategy breakdown, runs 5 test queries against both BM25
and vector stores, and verifies parent-child chunk retrieval.
"""

import os
import sys
import tempfile
from collections import Counter
from typing import Dict, List

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.chunkers.parent_child import ParentChildChunker
from src.ingestion.extractors import get_extractor
from src.ingestion.pipeline import ingest_directory
from src.models import RetrievalResult
from src.storage.bm25_store import BM25Store
from src.storage.embedder import embed_batch, embed_text
from src.storage.vector_store import VectorStore

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")

TEST_QUERIES = [
    "How does authentication work?",
    "JWT token expiry",
    "database connection string",
    "how to deploy to production",
    "service-to-service communication",
]


def print_separator() -> None:
    """Print a visual separator line."""
    print("=" * 70)


def print_ingestion_stats(result: Dict) -> None:
    """Print summary of the ingestion pipeline run."""
    print(f"  Documents processed: {result['docs_processed']}")
    print(f"  Total chunks: {result['total_chunks']}")
    print(f"  Time: {result['time_seconds']}s")
    print()
    for doc in result["per_doc"]:
        print(
            f"    {doc['filename']:30s} "
            f"strategy={doc['strategy']:25s} "
            f"chunks={doc['chunk_count']}"
        )


def print_strategy_breakdown(
    vector_store: VectorStore, bm25_store: BM25Store
) -> None:
    """Print chunk counts grouped by chunking strategy."""
    stats = vector_store.get_stats()
    print(f"  Vector store: {stats['total_chunks']} chunks")
    print(f"  BM25 store:   {bm25_store.get_chunk_count()} chunks")


def print_query_results(
    results: List[RetrievalResult], method: str
) -> None:
    """Print top results for a single query."""
    if not results:
        print(f"    [{method}] No results found")
        return
    for i, r in enumerate(results[:3]):
        preview = r.chunk.content[:100].replace("\n", " ")
        if len(r.chunk.content) > 100:
            preview += "..."
        print(
            f"    [{method}] #{i+1} "
            f"score={r.score:.4f} "
            f"| {preview}"
        )


def run_queries(
    vector_store: VectorStore, bm25_store: BM25Store
) -> None:
    """Run all test queries against both stores and print results."""
    for query in TEST_QUERIES:
        print(f"\n  Query: \"{query}\"")
        print()

        # BM25 search
        bm25_results = bm25_store.search(query, top_k=3)
        print_query_results(bm25_results, "BM25")
        print()

        # Vector search
        query_emb = embed_text(query)
        vec_results = vector_store.search(query_emb, top_k=3)
        print_query_results(vec_results, "Vector")


def verify_parent_child(tmpdir: str) -> None:
    """Verify parent-child retrieval with a dedicated chunker pass."""
    # Use a separate vector store so parent-child chunks are isolated
    pc_store = VectorStore(
        path=os.path.join(tmpdir, "chromadb_pc")
    )

    # Extract and chunk with ParentChildChunker explicitly
    md_path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
    doc = get_extractor("markdown").extract(md_path)
    chunker = ParentChildChunker(parent_size=100, child_size=30)
    chunks = chunker.chunk(doc)

    # Embed and store
    texts = [c.content for c in chunks]
    embeddings = embed_batch(texts)
    for chunk, emb in zip(chunks, embeddings):
        chunk.embedding = emb
    pc_store.add_chunks(chunks)

    parents = [c for c in chunks if c.metadata.is_parent]
    children = [c for c in chunks if c.metadata.parent_chunk_id]
    print(
        f"  ParentChildChunker produced "
        f"{len(parents)} parents + {len(children)} children"
    )

    # Verify: retrieve a child, then fetch its parent
    resolved = 0
    for child in children[:3]:
        parent_id = child.metadata.parent_chunk_id
        parent = pc_store.get_parent_chunk(parent_id)
        if parent:
            resolved += 1
            child_preview = child.content[:80].replace("\n", " ")
            parent_preview = parent.content[:80].replace("\n", " ")
            print(f"\n  Child:  {child_preview}...")
            print(f"  Parent: {parent_preview}...")
            print(
                f"  Child tokens: {child.token_count}, "
                f"Parent tokens: {parent.token_count}"
            )

    print(f"\n  Resolved {resolved}/{min(3, len(children))} "
          f"parent lookups")
    if resolved > 0:
        print("  Parent-child retrieval verified!")


def main() -> None:
    """Run the full Day 2 verification pipeline."""
    print_separator()
    print("DAY 2 VERIFICATION — Embeddings + Storage + Pipeline")
    print_separator()

    # Use temp directory so we don't pollute project data/
    with tempfile.TemporaryDirectory() as tmpdir:
        chroma_path = os.path.join(tmpdir, "chromadb")
        vector_store = VectorStore(path=chroma_path)
        bm25_store = BM25Store()

        # 1. Ingest
        print("\n[1] INGESTION")
        print_separator()
        result = ingest_directory(
            SAMPLE_DIR, vector_store, bm25_store
        )
        print_ingestion_stats(result)

        # 2. Storage stats
        print()
        print("[2] STORAGE STATS")
        print_separator()
        print_strategy_breakdown(vector_store, bm25_store)

        # 3 & 4. Test queries
        print()
        print("[3] TEST QUERIES (BM25 + Vector)")
        print_separator()
        run_queries(vector_store, bm25_store)

        # 5. Parent-child verification
        print()
        print("[4] PARENT-CHILD VERIFICATION")
        print_separator()
        verify_parent_child(tmpdir)

    print()
    print_separator()
    print("Day 2 verification complete.")
    print_separator()


if __name__ == "__main__":
    main()
