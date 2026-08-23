"""
Hybrid retriever using Reciprocal Rank Fusion (RRF).

Combines BM25 keyword results and dense vector results into a
single ranked list, deduplicating by chunk_id.
"""

from typing import Dict, List

from loguru import logger

from src import config
from src.models import RetrievalResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_retriever import VectorRetriever

RRF_K = 60


class HybridRetriever:
    """Combines BM25 and vector retrieval via Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
    ) -> None:
        """
        Initialize with both retriever components.

        Args:
            bm25_retriever: BM25Retriever instance.
            vector_retriever: VectorRetriever instance.
        """
        self._bm25 = bm25_retriever
        self._vector = vector_retriever

    def retrieve(
        self, query: str, top_k: int = 30
    ) -> List[RetrievalResult]:
        """
        Retrieve and fuse results from BM25 and vector search via RRF.

        Args:
            query: The search query string.
            top_k: Maximum number of fused results to return.

        Returns:
            List of RetrievalResult sorted by RRF score descending.
        """
        bm25_results = self._bm25.retrieve(query)
        vector_results = self._vector.retrieve(query)

        fused = self._fuse(bm25_results, vector_results)
        fused.sort(key=lambda r: r.score, reverse=True)
        top_results = fused[:top_k]

        self._log_overlap(bm25_results, vector_results)
        logger.info(
            "Hybrid retrieved {} fused results for query: {}",
            len(top_results), query[:80],
        )
        return top_results

    def _fuse(
        self,
        bm25_results: List[RetrievalResult],
        vector_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) across both lists.

        Args:
            bm25_results: Ranked BM25 results.
            vector_results: Ranked vector results.

        Returns:
            Deduplicated list with RRF scores.
        """
        scores: Dict[str, float] = {}
        chunks: Dict[str, RetrievalResult] = {}

        for rank, result in enumerate(bm25_results):
            cid = result.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            chunks[cid] = result

        for rank, result in enumerate(vector_results):
            cid = result.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            if cid not in chunks:
                chunks[cid] = result

        fused: List[RetrievalResult] = []
        for cid, rrf_score in scores.items():
            fused.append(
                RetrievalResult(
                    chunk=chunks[cid].chunk,
                    score=rrf_score,
                    retrieval_method="hybrid",
                )
            )
        return fused

    def _log_overlap(
        self,
        bm25_results: List[RetrievalResult],
        vector_results: List[RetrievalResult],
    ) -> None:
        """
        Log how many results came from BM25 only, vector only, or both.

        Args:
            bm25_results: Results from BM25 retriever.
            vector_results: Results from vector retriever.
        """
        bm25_ids = {r.chunk.chunk_id for r in bm25_results}
        vector_ids = {r.chunk.chunk_id for r in vector_results}
        both = bm25_ids & vector_ids
        bm25_only = bm25_ids - vector_ids
        vector_only = vector_ids - bm25_ids
        logger.info(
            "Overlap: {} both, {} BM25-only, {} vector-only",
            len(both), len(bm25_only), len(vector_only),
        )
