"""
RAGAS-style evaluation metrics.

Provides retrieval metrics (Recall@K, MRR, Context Precision) and
generation metrics (Answer Relevancy, Faithfulness) for benchmarking.
"""

import math
from typing import List

from src.models import RetrievalResult


def recall_at_k(
    retrieved_ids: List[str], relevant_ids: List[str], k: int
) -> float:
    """Compute Recall@K for retrieved vs relevant document IDs.

    Args:
        retrieved_ids: Source paths from retrieved chunks.
        relevant_ids: Ground-truth relevant document IDs.
        k: Number of top results to consider.

    Returns:
        Fraction of relevant docs found in top-k results.
    """
    if not relevant_ids:
        return 1.0
    top_k = set(retrieved_ids[:k])
    hits = top_k & set(relevant_ids)
    return len(hits) / len(relevant_ids)


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """Compute Mean Reciprocal Rank.

    Args:
        retrieved_ids: Source paths from retrieved chunks.
        relevant_ids: Ground-truth relevant document IDs.

    Returns:
        1/rank of first relevant hit, or 0 if none found.
    """
    relevant_set = set(relevant_ids)
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def context_precision(
    retrieved_ids: List[str], relevant_ids: List[str]
) -> float:
    """Compute precision of retrieved results.

    Args:
        retrieved_ids: Source paths from retrieved chunks.
        relevant_ids: Ground-truth relevant document IDs.

    Returns:
        Fraction of retrieved docs that are relevant.
    """
    if not retrieved_ids:
        return 0.0
    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)
    hits = retrieved_set & relevant_set
    return len(hits) / len(retrieved_set)


def answer_relevancy(answer: str, question: str) -> float:
    """Compute answer relevancy via embedding cosine similarity.

    Args:
        answer: The generated answer text.
        question: The original question.

    Returns:
        Cosine similarity between answer and question embeddings.
    """
    from src.storage.embedder import embed_text

    a_emb = embed_text(answer)
    q_emb = embed_text(question)
    return _cosine_similarity(a_emb, q_emb)


def faithfulness_score(
    answer: str, chunks: List[RetrievalResult]
) -> float:
    """Compute faithfulness score via NLI entailment.

    Args:
        answer: The generated answer text.
        chunks: Retrieved chunks used as context.

    Returns:
        Faithfulness score between 0 and 1.
    """
    from src.generation.faithfulness import score_faithfulness

    score, _ = score_faithfulness(answer, chunks)
    return score


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First embedding vector.
        b: Second embedding vector.

    Returns:
        Cosine similarity in range [-1, 1].
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
