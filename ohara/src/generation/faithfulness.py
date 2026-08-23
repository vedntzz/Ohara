"""
Faithfulness scoring via Natural Language Inference.

Uses cross-encoder/nli-deberta-v3-base to check whether each claim
in the generated answer is entailed by the retrieved source chunks.
"""

import math
import re
from typing import List, Tuple

from loguru import logger

from src import config
from src.models import RetrievalResult

_model = None


def _get_model():
    """Load and cache the NLI cross-encoder model as a singleton."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading NLI model: {}", config.NLI_MODEL)
        _model = CrossEncoder(config.NLI_MODEL)
    return _model


def reset_model() -> None:
    """Reset the cached model (useful for testing)."""
    global _model
    _model = None


def score_faithfulness(
    answer_text: str,
    chunks: List[RetrievalResult],
) -> Tuple[float, List[str]]:
    """Score how faithful the answer is to the source chunks.

    Args:
        answer_text: The generated answer text (citations stripped).
        chunks: Retrieved chunks used as generation context.

    Returns:
        Tuple of (overall_score, flagged_claims) where score is 0-1
        and flagged_claims lists unsupported sentences.
    """
    claims = _split_into_claims(answer_text)
    if not claims:
        return 1.0, []

    chunk_contents = [r.chunk.content for r in chunks if r.chunk.content]
    if not chunk_contents:
        return 0.0, claims

    supported_count = 0
    flagged: List[str] = []

    for claim in claims:
        score, is_supported = _score_claim(claim, chunk_contents)
        if is_supported:
            supported_count += 1
        else:
            flagged.append(claim)
            logger.debug("Flagged claim ({:.3f}): {}", score, claim[:80])

    overall = supported_count / len(claims)
    logger.info(
        "Faithfulness: {:.3f} ({}/{} claims supported)",
        overall, supported_count, len(claims),
    )
    return overall, flagged


def _split_into_claims(text: str) -> List[str]:
    """Split text into individual claim sentences.

    Args:
        text: Answer text to split.

    Returns:
        List of sentences with at least 4 words.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip().split()) >= 4]


def _score_claim(
    claim: str,
    chunk_contents: List[str],
) -> Tuple[float, bool]:
    """Score a single claim against all source chunks.

    Args:
        claim: A single claim sentence.
        chunk_contents: List of source chunk texts.

    Returns:
        Tuple of (best_entailment_score, is_supported).
    """
    model = _get_model()
    pairs = [(chunk, claim) for chunk in chunk_contents]
    logits = model.predict(pairs)

    best_entailment = 0.0
    for row in logits:
        probs = _softmax(row.tolist())
        # Index 1 = entailment for nli-deberta-v3-base
        best_entailment = max(best_entailment, probs[1])

    return best_entailment, best_entailment > 0.5


def _softmax(logits: List[float]) -> List[float]:
    """Compute softmax over a list of logits.

    Args:
        logits: Raw logit values (3-element for NLI).

    Returns:
        Probability distribution summing to 1.0.
    """
    max_val = max(logits)
    exps = [math.exp(x - max_val) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]
