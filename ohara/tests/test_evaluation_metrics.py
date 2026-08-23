# Unit tests for evaluation metrics (Recall, Precision, MRR, nDCG, Citation Precision).
from unittest.mock import MagicMock
import pytest
from src.evaluation.metrics import (
    citation_precision, context_precision, mrr, ndcg_at_k, precision_at_k, recall_at_k,
)
from src.models import Citation, RetrievalResult

class TestEvaluationMetrics:
    # Test recall@k with full, partial, and zero matches.
    def test_recall_at_k(self):
        retrieved = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"]
        assert recall_at_k(retrieved, ["doc_a", "doc_b"], k=5) == 1.0
        assert recall_at_k(retrieved, ["doc_a", "doc_z"], k=5) == 0.5
        assert recall_at_k(retrieved, ["doc_x", "doc_y"], k=5) == 0.0
        assert recall_at_k(retrieved, [], k=5) == 1.0

    # Test precision@k calculation.
    def test_precision_at_k(self):
        retrieved = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"]
        assert precision_at_k(retrieved, ["doc_a", "doc_b"], k=2) == 1.0
        assert precision_at_k(retrieved, ["doc_a"], k=5) == 0.2
        assert precision_at_k(retrieved, [], k=5) == 0.0

    # Test Mean Reciprocal Rank (MRR).
    def test_mrr(self):
        assert mrr(["doc_a", "doc_b", "doc_c"], ["doc_a"]) == 1.0
        assert mrr(["doc_x", "doc_a", "doc_c"], ["doc_a"]) == 0.5
        assert mrr(["doc_x", "doc_y", "doc_a"], ["doc_a"]) == 1.0 / 3.0
        assert mrr(["doc_x", "doc_y", "doc_z"], ["doc_a"]) == 0.0

    # Test Normalized Discounted Cumulative Gain (nDCG@K).
    def test_ndcg_at_k(self):
        retrieved = ["doc_a", "doc_b", "doc_c"]
        assert ndcg_at_k(retrieved, ["doc_a"], k=3) == 1.0
        assert ndcg_at_k(["doc_x", "doc_a"], ["doc_a"], k=2) < 1.0
        assert ndcg_at_k(retrieved, [], k=3) == 1.0
        assert ndcg_at_k(["doc_x", "doc_y"], ["doc_a"], k=2) == 0.0

    # Test context precision over retrieved documents.
    def test_context_precision(self):
        assert context_precision(["doc_a", "doc_b"], ["doc_a", "doc_b"]) == 1.0
        assert context_precision(["doc_a", "doc_x"], ["doc_a"]) == 0.5
        assert context_precision([], ["doc_a"]) == 0.0

    # Test citation precision validation.
    def test_citation_precision(self):
        r1, r2 = MagicMock(), MagicMock()
        r1.chunk.chunk_id, r2.chunk.chunk_id = "c1", "c2"
        chunks = [r1, r2]
        c_valid = Citation(claim_text="Claim", chunk_id="c1", source_path="doc.txt")
        c_invalid = Citation(claim_text="Claim", chunk_id="c_fake", source_path="doc.txt")
        assert citation_precision([c_valid], chunks) == 1.0
        assert citation_precision([c_valid, c_invalid], chunks) == 0.5
        assert citation_precision([], chunks) == 1.0
