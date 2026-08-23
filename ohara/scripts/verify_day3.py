"""
Day 3 verification script.

Ingests sample_docs/, runs 5 test queries through all 4 retrieval
methods via retrieve_compare(), prints comparison tables, highlights
reranking changes, shows average timing, and finds BM25/vector
exclusive results.
"""

import os
import sys
import tempfile
from typing import Dict, List, Set

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.pipeline import ingest_directory
from src.models import RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline
from src.storage.bm25_store import BM25Store
from src.storage.vector_store import VectorStore

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")

TEST_QUERIES = [
    "How does authentication work?",
    "JWT token expiry",
    "database connection string",
    "how to deploy to production",
    "service-to-service communication",
]

METHODS = ["bm25", "vector", "hybrid", "full"]


def print_sep() -> None:
    """Print a visual separator line."""
    print("=" * 78)


def result_label(r: RetrievalResult) -> str:
    """Format a result as 'title | score' for table display."""
    title = r.chunk.metadata.title
    preview = r.chunk.content[:50].replace("\n", " ")
    return f"{title}: {preview}... ({r.score:.4f})"


def short_label(r: RetrievalResult) -> str:
    """Short one-line label for a result."""
    preview = r.chunk.content[:60].replace("\n", " ")
    if len(r.chunk.content) > 60:
        preview += "..."
    return f"{r.score:.4f} | {preview}"


def print_comparison_table(
    query: str, comparison: Dict
) -> bool:
    """
    Print a comparison table for one query across all methods.

    Returns True if reranking changed the top result vs hybrid.
    """
    print(f"\n  Query: \"{query}\"")
    print(f"  {'Method':<10} {'#1 Result':<38} {'#2 Result':<38}")
    print(f"  {'-'*10} {'-'*38} {'-'*38}")

    for method in METHODS:
        results = comparison[method]["results"]
        cols = []
        for i in range(2):
            if i < len(results):
                r = results[i]
                preview = r.chunk.content[:30].replace("\n", " ")
                cols.append(f"{r.score:.4f} {preview}...")
            else:
                cols.append("(none)")
        timing = comparison[method]["timing_ms"]
        print(f"  {method:<10} {cols[0]:<38} {cols[1]:<38} {timing:.0f}ms")

    # Check if reranking changed the top result
    hybrid_results = comparison["hybrid"]["results"]
    full_results = comparison["full"]["results"]
    changed = False
    if hybrid_results and full_results:
        h_top = hybrid_results[0].chunk.chunk_id
        f_top = full_results[0].chunk.chunk_id
        if h_top != f_top:
            changed = True
            print("  ** RERANK CHANGED TOP RESULT **")

    return changed


def print_timing_summary(all_comparisons: List[Dict]) -> None:
    """Print average retrieval time per method across all queries."""
    print("\n  Average retrieval time per method:")
    print(f"  {'Method':<10} {'Avg ms':>10}")
    print(f"  {'-'*10} {'-'*10}")

    for method in METHODS:
        times = [
            c[method]["timing_ms"] for c in all_comparisons
        ]
        avg = sum(times) / len(times) if times else 0
        print(f"  {method:<10} {avg:>10.1f}")


def find_exclusive_results(
    all_comparisons: List[Dict],
) -> None:
    """Find and print one example where BM25/vector found unique results."""
    bm25_exclusive_example = None
    vector_exclusive_example = None

    for i, comp in enumerate(all_comparisons):
        bm25_ids = _result_ids(comp["bm25"]["results"])
        vector_ids = _result_ids(comp["vector"]["results"])

        bm25_only = bm25_ids - vector_ids
        vector_only = vector_ids - bm25_ids

        if bm25_only and not bm25_exclusive_example:
            chunk = _find_chunk(
                comp["bm25"]["results"], bm25_only
            )
            if chunk:
                bm25_exclusive_example = (
                    TEST_QUERIES[i], chunk
                )

        if vector_only and not vector_exclusive_example:
            chunk = _find_chunk(
                comp["vector"]["results"], vector_only
            )
            if chunk:
                vector_exclusive_example = (
                    TEST_QUERIES[i], chunk
                )

        if bm25_exclusive_example and vector_exclusive_example:
            break

    if bm25_exclusive_example:
        query, r = bm25_exclusive_example
        print(f"\n  BM25-only find for \"{query}\":")
        print(f"    {short_label(r)}")
    else:
        print("\n  No BM25-exclusive results found (expected with 2-doc corpus)")

    if vector_exclusive_example:
        query, r = vector_exclusive_example
        print(f"\n  Vector-only find for \"{query}\":")
        print(f"    {short_label(r)}")
    else:
        print("\n  No vector-exclusive results found")


def _result_ids(results: List[RetrievalResult]) -> Set[str]:
    """Extract chunk IDs from a results list."""
    return {r.chunk.chunk_id for r in results}


def _find_chunk(
    results: List[RetrievalResult], target_ids: Set[str]
) -> RetrievalResult:
    """Return the first result whose chunk_id is in target_ids."""
    for r in results:
        if r.chunk.chunk_id in target_ids:
            return r
    return None


def main() -> None:
    """Run the full Day 3 verification."""
    print_sep()
    print("DAY 3 VERIFICATION — Retrieval Pipeline")
    print_sep()

    with tempfile.TemporaryDirectory() as tmpdir:
        chroma_path = os.path.join(tmpdir, "chromadb")
        vector_store = VectorStore(path=chroma_path)
        bm25_store = BM25Store()

        # 1. Ingest
        print("\n[1] INGESTION")
        print_sep()
        result = ingest_directory(
            SAMPLE_DIR, vector_store, bm25_store
        )
        print(
            f"  {result['docs_processed']} docs, "
            f"{result['total_chunks']} chunks, "
            f"{result['time_seconds']}s"
        )

        # 2. Build retrieval pipeline
        pipeline = RetrievalPipeline(vector_store, bm25_store)

        # 3. Compare queries
        print("\n[2] RETRIEVAL COMPARISON (5 queries x 4 methods)")
        print_sep()

        all_comparisons: List[Dict] = []
        rerank_changes = 0

        for query in TEST_QUERIES:
            comparison = pipeline.retrieve_compare(query)
            all_comparisons.append(comparison)
            changed = print_comparison_table(query, comparison)
            if changed:
                rerank_changes += 1

        # 4. Reranking summary
        print(f"\n  Reranking changed top result in "
              f"{rerank_changes}/{len(TEST_QUERIES)} queries")

        # 5. Timing summary
        print("\n[3] TIMING SUMMARY")
        print_sep()
        print_timing_summary(all_comparisons)

        # 6. Exclusive finds
        print("\n[4] BM25 vs VECTOR EXCLUSIVE FINDS")
        print_sep()
        find_exclusive_results(all_comparisons)

    print()
    print_sep()
    print("Day 3 verification complete.")
    print_sep()


if __name__ == "__main__":
    main()
