"""
BM25 keyword retriever.

Wraps the BM25Store to provide a standard retrieve() interface
that returns scored RetrievalResult objects.
"""

from typing import List

from loguru import logger

from src import config
from src.models import RetrievalResult
from src.storage.bm25_store import BM25Store


class BM25Retriever:
    """Retriever backed by BM25 keyword scoring."""

    def __init__(self, bm25_store: BM25Store) -> None:
        """
        Initialize with an existing BM25Store.

        Args:
            bm25_store: A populated BM25Store instance.
        """
        self._store = bm25_store

    def retrieve(
        self, query: str, top_k: int = config.TOP_K_BM25
    ) -> List[RetrievalResult]:
        """
        Retrieve chunks matching the query via BM25 scoring.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of RetrievalResult sorted by BM25 score descending.
        """
        results = self._store.search(query, top_k=top_k)
        for r in results:
            r.retrieval_method = "bm25"
        logger.info(
            "BM25 retrieved {} results for query: {}",
            len(results), query[:80],
        )
        return results
