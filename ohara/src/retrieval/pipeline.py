"""
Retrieval pipeline orchestration.

Provides a single retrieve() entry point that runs the chosen
retrieval method (bm25, vector, hybrid, or full with reranking)
and tracks timing for each stage.
"""

import time
from typing import Dict, List

from loguru import logger

from src.models import RetrievalResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retriever import VectorRetriever
from src.storage.bm25_store import BM25Store
from src.storage.vector_store import VectorStore

VALID_METHODS = ("bm25", "vector", "hybrid", "full")


class RetrievalPipeline:
    """Orchestrates retrieval across all available methods."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
    ) -> None:
        """
        Initialize all retriever components from stores.

        Args:
            vector_store: Populated VectorStore instance.
            bm25_store: Populated BM25Store instance.
        """
        self._bm25 = BM25Retriever(bm25_store)
        self._vector = VectorRetriever(vector_store)
        self._hybrid = HybridRetriever(self._bm25, self._vector)
        self._reranker = Reranker()

    def retrieve(
        self, query: str, method: str = "full"
    ) -> Dict:
        """
        Run a retrieval method and return results with timing.

        Args:
            query: The search query string.
            method: One of "bm25", "vector", "hybrid", or "full".

        Returns:
            Dict with "results", "method", and "timing_ms" keys.
        """
        if method not in VALID_METHODS:
            raise ValueError(
                f"Unknown method '{method}'. Use: {VALID_METHODS}"
            )

        t_start = time.time()
        results = self._run_method(query, method)
        elapsed_ms = (time.time() - t_start) * 1000

        logger.info(
            "Pipeline [{}]: {} results in {:.1f}ms for: {}",
            method, len(results), elapsed_ms, query[:80],
        )
        return {
            "results": results,
            "method": method,
            "timing_ms": round(elapsed_ms, 1),
        }

    def retrieve_compare(self, query: str) -> Dict:
        """
        Run all 4 methods and return results for comparison.

        Args:
            query: The search query string.

        Returns:
            Dict keyed by method name, each with results and timing.
        """
        comparison: Dict = {}
        for method in VALID_METHODS:
            comparison[method] = self.retrieve(query, method=method)
        return comparison

    def _run_method(
        self, query: str, method: str
    ) -> List[RetrievalResult]:
        """
        Dispatch to the appropriate retrieval method.

        Args:
            query: The search query string.
            method: The retrieval method name.

        Returns:
            List of RetrievalResult from the chosen method.
        """
        if method == "bm25":
            return self._bm25.retrieve(query)
        if method == "vector":
            return self._vector.retrieve(query)
        if method == "hybrid":
            return self._hybrid.retrieve(query)
        # "full" = hybrid + rerank
        hybrid_results = self._hybrid.retrieve(query)
        return self._reranker.rerank(query, hybrid_results)
