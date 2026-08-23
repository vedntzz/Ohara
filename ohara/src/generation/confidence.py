"""
Confidence scoring for query responses.

Combines retrieval quality, source diversity, and optional faithfulness
score into a composite confidence value mapped to HIGH/MEDIUM/LOW.
"""

from typing import List, Optional, Tuple

from loguru import logger

from src import config
from src.models import RetrievalResult


def calculate_confidence(
    results: List[RetrievalResult],
    faithfulness_score: Optional[float] = None,
) -> Tuple[float, str]:
    """Calculate composite confidence score and label.

    Args:
        results: Retrieved results with scores.
        faithfulness_score: NLI faithfulness score (0-1), if available.

    Returns:
        Tuple of (numeric_score, label) where label is HIGH/MEDIUM/LOW.
    """
    retrieval_quality = _retrieval_quality(results)
    diversity = _source_diversity(results)

    if faithfulness_score is not None:
        score = (
            0.4 * retrieval_quality
            + 0.2 * diversity
            + 0.4 * faithfulness_score
        )
    else:
        score = 0.6 * retrieval_quality + 0.4 * diversity

    score = max(0.0, min(1.0, score))
    label = _score_to_label(score)

    logger.info(
        "Confidence: {:.3f} ({}) — retrieval={:.3f} diversity={:.3f} faith={}",
        score, label, retrieval_quality, diversity,
        f"{faithfulness_score:.3f}" if faithfulness_score is not None else "N/A",
    )
    return score, label


def _retrieval_quality(results: List[RetrievalResult]) -> float:
    """Average score of top-5 results, clamped to [0, 1]."""
    if not results:
        return 0.0
    top_scores = [r.score for r in results[:5]]
    avg = sum(top_scores) / len(top_scores)
    return max(0.0, min(1.0, avg))


def _source_diversity(results: List[RetrievalResult]) -> float:
    """Ratio of unique source paths to 3, capped at 1.0."""
    if not results:
        return 0.0
    unique = {r.chunk.metadata.source_path for r in results}
    return min(len(unique) / 3, 1.0)


def _score_to_label(score: float) -> str:
    """Map numeric score to HIGH/MEDIUM/LOW label."""
    if score >= config.CONFIDENCE_HIGH_THRESHOLD:
        return "HIGH"
    if score >= config.CONFIDENCE_LOW_THRESHOLD:
        return "MEDIUM"
    return "LOW"
