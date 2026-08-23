# Information retrieval and generation evaluation metrics.
import math
from typing import Any, List
from src.models import Citation, RetrievalResult

# Compute Recall@K for retrieved vs relevant document IDs.
def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    if not relevant_ids:
        return 1.0
    top_k = set(retrieved_ids[:k])
    hits = top_k & set(relevant_ids)
    return len(hits) / len(relevant_ids)

# Compute Precision@K for retrieved vs relevant document IDs.
def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    if not retrieved_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = set(top_k) & set(relevant_ids)
    return len(hits) / len(top_k)

# Compute Mean Reciprocal Rank (1/rank of first hit).
def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    relevant_set = set(relevant_ids)
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    return 0.0

# Compute Normalized Discounted Cumulative Gain at K.
def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    if not relevant_ids:
        return 1.0
    relevant_set = set(relevant_ids)
    dcg = sum(1.0 / math.log2(i + 2) for i, doc_id in enumerate(retrieved_ids[:k]) if doc_id in relevant_set)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0

# Compute overall context precision of retrieved results.
def context_precision(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    if not retrieved_ids:
        return 0.0
    hits = set(retrieved_ids) & set(relevant_ids)
    return len(hits) / len(set(retrieved_ids))

# Compute answer relevancy via embedding cosine similarity.
def answer_relevancy(answer: str, question: str) -> float:
    from src.storage.embedder import embed_text
    if not answer.strip() or not question.strip():
        return 0.0
    a_emb = embed_text(answer)
    q_emb = embed_text(question)
    return _cosine_similarity(a_emb, q_emb)

# Compute factual faithfulness score via NLI entailment.
def faithfulness_score(answer: str, chunks: List[RetrievalResult]) -> float:
    from src.generation.faithfulness import score_faithfulness
    score, _ = score_faithfulness(answer, chunks)
    return score

# Compute citation precision against retrieved source chunks.
def citation_precision(citations: List[Citation], chunks: List[RetrievalResult]) -> float:
    if not citations:
        return 1.0
    valid_ids = {c.chunk.chunk_id for c in chunks}
    valid_citations = [c for c in citations if c.chunk_id in valid_ids]
    return len(valid_citations) / len(citations)

# Compute cosine similarity between two 1D vectors.
def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0
