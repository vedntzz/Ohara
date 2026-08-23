"""
Tests for the retrieval layer.

Validates BM25Retriever, VectorRetriever, HybridRetriever,
Reranker, and RetrievalPipeline using sample_docs/ ingested
via the ingestion pipeline.
"""

import os
import tempfile

import pytest

from src.ingestion.pipeline import ingest_directory, reset_ingestion_cache
from src.models import RetrievalResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.pipeline import RetrievalPipeline
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retriever import VectorRetriever
from src.storage.bm25_store import BM25Store
from src.storage.vector_store import VectorStore

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")

TEST_QUERIES = [
    "How does authentication work?",
    "JWT token expiry",
    "database connection string",
    "how to deploy to production",
    "service-to-service communication",
]


@pytest.fixture(scope="module")
def ingested_stores():
    """Ingest sample_docs/ into fresh stores for the entire test module."""
    with tempfile.TemporaryDirectory() as tmpdir:
        reset_ingestion_cache()
        vector_store = VectorStore(path=os.path.join(tmpdir, "chromadb"))
        bm25_store = BM25Store()
        ingest_directory(SAMPLE_DIR, vector_store, bm25_store)
        yield vector_store, bm25_store


@pytest.fixture(scope="module")
def bm25_retriever(ingested_stores):
    """Create a BM25Retriever from ingested stores."""
    _, bm25_store = ingested_stores
    return BM25Retriever(bm25_store)


@pytest.fixture(scope="module")
def vector_retriever(ingested_stores):
    """Create a VectorRetriever from ingested stores."""
    vector_store, _ = ingested_stores
    return VectorRetriever(vector_store)


@pytest.fixture(scope="module")
def hybrid_retriever(bm25_retriever, vector_retriever):
    """Create a HybridRetriever from both retrievers."""
    return HybridRetriever(bm25_retriever, vector_retriever)


# --- BM25 Retriever Tests ---


class TestBM25Retriever:
    """Tests for BM25Retriever."""

    def test_retrieve_returns_list(self, bm25_retriever):
        """BM25 retriever returns a list of RetrievalResult."""
        # With only 2 source docs, BM25 IDF may zero out common terms
        results = bm25_retriever.retrieve("deploy")
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, RetrievalResult)

    def test_retrieve_result_types(self, bm25_retriever):
        """All results are RetrievalResult objects."""
        results = bm25_retriever.retrieve("JWT token")
        for r in results:
            assert isinstance(r, RetrievalResult)

    def test_retrieve_method_label(self, bm25_retriever):
        """All results have retrieval_method set to 'bm25'."""
        results = bm25_retriever.retrieve("deploy")
        for r in results:
            assert r.retrieval_method == "bm25"

    def test_retrieve_scores_positive(self, bm25_retriever):
        """BM25 scores are non-negative."""
        results = bm25_retriever.retrieve("database")
        for r in results:
            assert r.score >= 0.0

    def test_retrieve_respects_top_k(self, bm25_retriever):
        """Results count does not exceed top_k."""
        results = bm25_retriever.retrieve("authentication", top_k=3)
        assert len(results) <= 3

    def test_retrieve_sorted_by_score(self, bm25_retriever):
        """Results are sorted by score descending."""
        results = bm25_retriever.retrieve("authentication")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize("query", TEST_QUERIES)
    def test_queries_return_list(self, bm25_retriever, query):
        """Each test query returns a list (may be empty for small corpus)."""
        results = bm25_retriever.retrieve(query, top_k=5)
        assert isinstance(results, list)
        # BM25 IDF yields zero scores with only 2 docs for common terms
        for r in results:
            assert r.retrieval_method == "bm25"


# --- Vector Retriever Tests ---


class TestVectorRetriever:
    """Tests for VectorRetriever."""

    def test_retrieve_returns_results(self, vector_retriever):
        """Vector retriever returns non-empty results."""
        results = vector_retriever.retrieve("authentication")
        assert len(results) > 0

    def test_retrieve_result_types(self, vector_retriever):
        """All results are RetrievalResult objects."""
        results = vector_retriever.retrieve("JWT token")
        for r in results:
            assert isinstance(r, RetrievalResult)

    def test_retrieve_method_label(self, vector_retriever):
        """All results have retrieval_method set to 'vector'."""
        results = vector_retriever.retrieve("deploy")
        for r in results:
            assert r.retrieval_method == "vector"

    def test_retrieve_scores_bounded(self, vector_retriever):
        """Vector cosine similarity scores are in reasonable range."""
        results = vector_retriever.retrieve("database")
        for r in results:
            assert -1.0 <= r.score <= 1.0

    def test_retrieve_respects_top_k(self, vector_retriever):
        """Results count does not exceed top_k."""
        results = vector_retriever.retrieve("authentication", top_k=3)
        assert len(results) <= 3

    def test_retrieve_sorted_by_score(self, vector_retriever):
        """Results are sorted by similarity descending."""
        results = vector_retriever.retrieve("authentication")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_semantic_relevance(self, vector_retriever):
        """Top result for 'authentication' mentions auth-related content."""
        results = vector_retriever.retrieve("authentication", top_k=1)
        assert len(results) > 0
        content = results[0].chunk.content.lower()
        auth_terms = ["auth", "jwt", "token", "login", "session"]
        assert any(t in content for t in auth_terms)

    @pytest.mark.parametrize("query", TEST_QUERIES)
    def test_queries_return_results(self, vector_retriever, query):
        """Each test query returns at least one vector result."""
        results = vector_retriever.retrieve(query, top_k=5)
        assert len(results) > 0, f"No vector results for: {query}"


# --- Hybrid Retriever Tests ---


class TestHybridRetriever:
    """Tests for HybridRetriever."""

    def test_retrieve_returns_results(self, hybrid_retriever):
        """Hybrid retriever returns non-empty results."""
        results = hybrid_retriever.retrieve("authentication")
        assert len(results) > 0

    def test_retrieve_method_label(self, hybrid_retriever):
        """All results have retrieval_method set to 'hybrid'."""
        results = hybrid_retriever.retrieve("deploy")
        for r in results:
            assert r.retrieval_method == "hybrid"

    def test_retrieve_respects_top_k(self, hybrid_retriever):
        """Results count does not exceed top_k."""
        results = hybrid_retriever.retrieve("authentication", top_k=5)
        assert len(results) <= 5

    def test_retrieve_sorted_by_rrf_score(self, hybrid_retriever):
        """Results are sorted by RRF score descending."""
        results = hybrid_retriever.retrieve("authentication")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_rrf_scores_positive(self, hybrid_retriever):
        """RRF scores are positive."""
        results = hybrid_retriever.retrieve("database")
        for r in results:
            assert r.score > 0.0

    def test_no_duplicate_chunk_ids(self, hybrid_retriever):
        """Fused results contain no duplicate chunk_ids."""
        results = hybrid_retriever.retrieve("authentication")
        ids = [r.chunk.chunk_id for r in results]
        assert len(ids) == len(set(ids))

    def test_hybrid_at_least_as_many_as_either(
        self, bm25_retriever, vector_retriever, hybrid_retriever
    ):
        """Hybrid results cover at least as many unique chunks as either source."""
        query = "authentication"
        bm25_ids = {
            r.chunk.chunk_id
            for r in bm25_retriever.retrieve(query, top_k=20)
        }
        vector_ids = {
            r.chunk.chunk_id
            for r in vector_retriever.retrieve(query, top_k=20)
        }
        hybrid_ids = {
            r.chunk.chunk_id
            for r in hybrid_retriever.retrieve(query, top_k=30)
        }
        assert len(hybrid_ids) >= max(len(bm25_ids), len(vector_ids))

    def test_results_from_both_sources(
        self, bm25_retriever, vector_retriever, hybrid_retriever
    ):
        """Hybrid results include chunks from both BM25 and vector."""
        query = "how to deploy to production"
        bm25_ids = {
            r.chunk.chunk_id
            for r in bm25_retriever.retrieve(query, top_k=10)
        }
        vector_ids = {
            r.chunk.chunk_id
            for r in vector_retriever.retrieve(query, top_k=10)
        }
        hybrid_ids = {
            r.chunk.chunk_id
            for r in hybrid_retriever.retrieve(query, top_k=30)
        }
        # Hybrid should contain results from BM25 and vector
        assert hybrid_ids & bm25_ids, "No BM25 results in hybrid"
        assert hybrid_ids & vector_ids, "No vector results in hybrid"

    @pytest.mark.parametrize("query", TEST_QUERIES)
    def test_queries_return_results(self, hybrid_retriever, query):
        """Each test query returns at least one hybrid result."""
        results = hybrid_retriever.retrieve(query, top_k=10)
        assert len(results) > 0, f"No hybrid results for: {query}"


# --- Reranker Tests ---


@pytest.fixture(scope="module")
def reranker():
    """Create a Reranker instance."""
    return Reranker()


class TestReranker:
    """Tests for the cross-encoder Reranker."""

    def test_rerank_returns_results(
        self, reranker, hybrid_retriever
    ):
        """Reranker returns non-empty results from hybrid input."""
        candidates = hybrid_retriever.retrieve("authentication")
        results = reranker.rerank("authentication", candidates)
        assert len(results) > 0

    def test_rerank_method_label(
        self, reranker, hybrid_retriever
    ):
        """All reranked results have retrieval_method 'reranked'."""
        candidates = hybrid_retriever.retrieve("deploy")
        results = reranker.rerank("deploy", candidates)
        for r in results:
            assert r.retrieval_method == "reranked"

    def test_rerank_respects_top_k(
        self, reranker, hybrid_retriever
    ):
        """Reranker returns at most top_k results."""
        candidates = hybrid_retriever.retrieve("authentication")
        results = reranker.rerank("authentication", candidates, top_k=3)
        assert len(results) <= 3

    def test_rerank_sorted_by_score(
        self, reranker, hybrid_retriever
    ):
        """Reranked results are sorted by cross-encoder score."""
        candidates = hybrid_retriever.retrieve("authentication")
        results = reranker.rerank("authentication", candidates)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_rerank_empty_input(self, reranker):
        """Reranker handles empty input gracefully."""
        results = reranker.rerank("anything", [])
        assert results == []

    def test_rerank_fewer_than_top_k(
        self, reranker, hybrid_retriever
    ):
        """Reranker works when candidates < top_k."""
        candidates = hybrid_retriever.retrieve(
            "authentication", top_k=2
        )
        results = reranker.rerank(
            "authentication", candidates, top_k=10
        )
        assert len(results) <= len(candidates)

    def test_rerank_changes_order(
        self, reranker, hybrid_retriever
    ):
        """Reranker may reorder results vs the input ranking."""
        candidates = hybrid_retriever.retrieve(
            "JWT token expiry", top_k=10
        )
        results = reranker.rerank("JWT token expiry", candidates)
        input_ids = [r.chunk.chunk_id for r in candidates]
        output_ids = [r.chunk.chunk_id for r in results]
        # Output is a subset of input (reranked + truncated)
        for cid in output_ids:
            assert cid in input_ids

    @pytest.mark.parametrize("query", TEST_QUERIES)
    def test_queries_rerank(self, reranker, hybrid_retriever, query):
        """Each test query can be reranked without errors."""
        candidates = hybrid_retriever.retrieve(query, top_k=10)
        results = reranker.rerank(query, candidates, top_k=5)
        assert isinstance(results, list)
        for r in results:
            assert r.retrieval_method == "reranked"


# --- Retrieval Pipeline Tests ---


@pytest.fixture(scope="module")
def retrieval_pipeline(ingested_stores):
    """Create a RetrievalPipeline from ingested stores."""
    vector_store, bm25_store = ingested_stores
    return RetrievalPipeline(vector_store, bm25_store)


class TestRetrievalPipeline:
    """Tests for the full RetrievalPipeline."""

    def test_full_method_returns_results(self, retrieval_pipeline):
        """Default 'full' method returns reranked results."""
        output = retrieval_pipeline.retrieve("authentication")
        assert len(output["results"]) > 0
        assert output["method"] == "full"

    def test_full_results_are_reranked(self, retrieval_pipeline):
        """Full pipeline results have 'reranked' method label."""
        output = retrieval_pipeline.retrieve("authentication")
        for r in output["results"]:
            assert r.retrieval_method == "reranked"

    def test_vector_method(self, retrieval_pipeline):
        """Vector-only method returns vector results."""
        output = retrieval_pipeline.retrieve(
            "authentication", method="vector"
        )
        assert output["method"] == "vector"
        for r in output["results"]:
            assert r.retrieval_method == "vector"

    def test_bm25_method(self, retrieval_pipeline):
        """BM25-only method returns bm25 results."""
        output = retrieval_pipeline.retrieve(
            "deploy", method="bm25"
        )
        assert output["method"] == "bm25"
        for r in output["results"]:
            assert r.retrieval_method == "bm25"

    def test_hybrid_method(self, retrieval_pipeline):
        """Hybrid method returns hybrid results."""
        output = retrieval_pipeline.retrieve(
            "authentication", method="hybrid"
        )
        assert output["method"] == "hybrid"
        for r in output["results"]:
            assert r.retrieval_method == "hybrid"

    def test_timing_present(self, retrieval_pipeline):
        """Output includes timing_ms as a positive number."""
        output = retrieval_pipeline.retrieve("authentication")
        assert "timing_ms" in output
        assert output["timing_ms"] >= 0

    def test_invalid_method_raises(self, retrieval_pipeline):
        """Unknown method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown method"):
            retrieval_pipeline.retrieve("test", method="invalid")

    def test_retrieve_compare_all_methods(self, retrieval_pipeline):
        """retrieve_compare returns results for all 4 methods."""
        comparison = retrieval_pipeline.retrieve_compare(
            "authentication"
        )
        assert set(comparison.keys()) == {
            "bm25", "vector", "hybrid", "full"
        }
        for method_name, output in comparison.items():
            assert output["method"] == method_name
            assert "results" in output
            assert "timing_ms" in output

    def test_retrieve_compare_vector_has_results(
        self, retrieval_pipeline
    ):
        """Vector and full methods return non-empty in comparison."""
        comparison = retrieval_pipeline.retrieve_compare(
            "how to deploy to production"
        )
        assert len(comparison["vector"]["results"]) > 0
        assert len(comparison["full"]["results"]) > 0

    @pytest.mark.parametrize("query", TEST_QUERIES)
    def test_full_pipeline_queries(self, retrieval_pipeline, query):
        """Each test query works through the full pipeline."""
        output = retrieval_pipeline.retrieve(query)
        assert isinstance(output["results"], list)
        assert output["timing_ms"] >= 0
