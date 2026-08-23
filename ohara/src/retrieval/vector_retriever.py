"""
Dense vector retriever.

Embeds the query with sentence-transformers, searches ChromaDB,
and resolves parent chunks for parent-child retrieval.
"""

from typing import List

from loguru import logger

from src import config
from src.models import RetrievalResult
from src.storage.embedder import embed_text
from src.storage.vector_store import VectorStore


class VectorRetriever:
    """Retriever backed by dense embeddings and cosine similarity."""

    def __init__(self, vector_store: VectorStore) -> None:
        """
        Initialize with an existing VectorStore.

        Args:
            vector_store: A populated VectorStore instance.
        """
        self._store = vector_store

    def retrieve(
        self, query: str, top_k: int = config.TOP_K_VECTOR
    ) -> List[RetrievalResult]:
        """
        Retrieve chunks by semantic similarity to the query.

        For parent-child chunks, if a child matches, the parent chunk
        content is returned but the child's retrieval score is kept.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of RetrievalResult sorted by similarity descending.
        """
        query_embedding = embed_text(query)
        results = self._store.search(query_embedding, top_k=top_k)
        results = self._resolve_parents(results)

        for r in results:
            r.retrieval_method = "vector"

        logger.info(
            "Vector retrieved {} results for query: {}",
            len(results), query[:80],
        )
        return results

    def _resolve_parents(
        self, results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        Replace child chunks with their parent content when applicable.

        Keeps the child's retrieval score but swaps in the parent chunk
        so the user sees broader context.

        Args:
            results: Raw retrieval results from vector search.

        Returns:
            Results with parent chunks substituted where available.
        """
        resolved: List[RetrievalResult] = []
        seen_parents: set = set()

        for result in results:
            parent_id = result.chunk.metadata.parent_chunk_id
            if not parent_id:
                resolved.append(result)
                continue

            # Deduplicate: skip if we already included this parent
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)

            parent = self._store.get_parent_chunk(parent_id)
            if parent:
                resolved.append(
                    RetrievalResult(
                        chunk=parent,
                        score=result.score,
                        retrieval_method="vector",
                    )
                )
            else:
                resolved.append(result)

        return resolved
