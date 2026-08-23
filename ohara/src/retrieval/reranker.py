"""
Cross-encoder reranker.

Loads cross-encoder/ms-marco-MiniLM-L-6-v2 as a singleton and
rescores (query, chunk) pairs for precision-focused reranking.
"""

from typing import List, Tuple

from loguru import logger

from src import config
from src.models import RetrievalResult

_model = None


def _get_model():
    """Load and cache the cross-encoder model as a singleton."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading reranker model: {}", config.RERANKER_MODEL)
        _model = CrossEncoder(config.RERANKER_MODEL)
    return _model


def reset_model() -> None:
    """Reset the cached model (useful for testing)."""
    global _model
    _model = None


class Reranker:
    """Cross-encoder reranker for retrieval results."""

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = config.TOP_K_RERANK,
    ) -> List[RetrievalResult]:
        """
        Rescore results using a cross-encoder and return the top_k.

        Args:
            query: The original search query.
            results: Candidate results from a prior retrieval stage.
            top_k: Number of top results to return after reranking.

        Returns:
            List of RetrievalResult sorted by cross-encoder score.
        """
        if not results:
            return []

        model = _get_model()
        pairs = self._build_pairs(query, results)
        scores = model.predict(pairs).tolist()

        scored = list(zip(results, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        self._log_rank_changes(results, scored)

        reranked: List[RetrievalResult] = []
        for original, ce_score in scored[:top_k]:
            reranked.append(
                RetrievalResult(
                    chunk=original.chunk,
                    score=float(ce_score),
                    retrieval_method="reranked",
                )
            )
        return reranked

    def _build_pairs(
        self, query: str, results: List[RetrievalResult]
    ) -> List[Tuple[str, str]]:
        """
        Build (query, passage) pairs for cross-encoder scoring.

        Args:
            query: The search query.
            results: Retrieval results containing chunk content.

        Returns:
            List of (query, content) string tuples.
        """
        return [(query, r.chunk.content) for r in results]

    def _log_rank_changes(
        self,
        original: List[RetrievalResult],
        scored: List[Tuple[RetrievalResult, float]],
    ) -> None:
        """
        Log which results moved up or down after reranking.

        Args:
            original: Results in their original order.
            scored: Results paired with cross-encoder scores, sorted.
        """
        original_ids = [r.chunk.chunk_id for r in original]
        reranked_ids = [r.chunk.chunk_id for r, _ in scored]

        moved_up = []
        moved_down = []
        for new_rank, cid in enumerate(reranked_ids):
            old_rank = original_ids.index(cid)
            if new_rank < old_rank:
                moved_up.append(cid[:12])
            elif new_rank > old_rank:
                moved_down.append(cid[:12])

        logger.info(
            "Reranker: {} moved up, {} moved down, {} unchanged",
            len(moved_up), len(moved_down),
            len(original) - len(moved_up) - len(moved_down),
        )
