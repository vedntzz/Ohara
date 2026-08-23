"""
End-to-end query pipeline.

Orchestrates retrieval, generation, citation parsing, faithfulness
scoring, confidence calculation, and staleness detection into a
single query() call returning a QueryResponse. Handles edge cases:
empty queries, no results found, and all-stale sources.
"""

import time
from typing import List, Optional

from loguru import logger

from src.generation.citation_parser import parse_citations
from src.generation.confidence import calculate_confidence
from src.generation.faithfulness import score_faithfulness
from src.generation.generator import generate
from src.generation.staleness import check_staleness
from src.models import GeneratedAnswer, QueryResponse, RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline
from src.storage.bm25_store import BM25Store
from src.storage.vector_store import VectorStore


class QueryPipeline:
    """Full query pipeline from question to cited, scored answer."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
    ) -> None:
        """Initialize with populated stores.

        Args:
            vector_store: Populated VectorStore instance.
            bm25_store: Populated BM25Store instance.
        """
        self._retrieval = RetrievalPipeline(vector_store, bm25_store)

    def query(self, question: str) -> QueryResponse:
        """Run the full query pipeline.

        Handles empty queries and no-results-found gracefully.

        Args:
            question: The user's natural language question.

        Returns:
            QueryResponse with answer, citations, confidence, and timing.
        """
        if not question or not question.strip():
            logger.warning("Empty query received")
            return self._empty_query_response(question or "")

        # Step 1: Retrieve
        retrieval_out = self._retrieval.retrieve(question, method="full")
        results = retrieval_out["results"]
        retrieval_time_ms = retrieval_out["timing_ms"]

        # Step 2: Handle no results
        if not results:
            logger.warning("No results found for query: {}", question[:80])
            return self._no_results_response(question, retrieval_time_ms)

        # Step 3: Pre-generation confidence check
        pre_score, pre_label = calculate_confidence(results)
        if pre_label == "LOW":
            logger.warning("Low confidence ({:.3f}), skipping generation", pre_score)
            return self._low_confidence_response(question, results, retrieval_time_ms)

        # Step 4: Generate answer
        t_gen_start = time.time()
        raw_text = generate(question, results)
        gen_time_ms = round((time.time() - t_gen_start) * 1000, 1)

        # Step 5: Parse citations
        cleaned_text, citations = parse_citations(raw_text, results)

        # Step 6: Faithfulness scoring
        faith_score, flagged = score_faithfulness(cleaned_text, results)

        # Step 7: Final confidence with faithfulness
        final_score, final_label = calculate_confidence(
            results, faithfulness_score=faith_score
        )

        # Step 8: Staleness check
        staleness_warning = check_staleness(results)

        # Step 9: Build response
        answer = GeneratedAnswer(
            answer_text=cleaned_text,
            citations=citations,
            confidence=final_label,
            faithfulness_score=faith_score,
            flagged_claims=flagged,
            staleness_warning=staleness_warning,
        )

        logger.info(
            "Query complete: confidence={} faith={:.3f} retrieval={:.1f}ms gen={:.1f}ms",
            final_label, faith_score, retrieval_time_ms, gen_time_ms,
        )

        return QueryResponse(
            answer=answer,
            raw_chunks=results,
            query=question,
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=gen_time_ms,
        )

    def _empty_query_response(self, question: str) -> QueryResponse:
        """Build a response for empty queries."""
        return QueryResponse(
            answer=None,
            raw_chunks=[],
            query=question,
            retrieval_time_ms=0.0,
            generation_time_ms=0.0,
        )

    def _no_results_response(
        self, question: str, retrieval_time_ms: float
    ) -> QueryResponse:
        """Build a response when no results are found."""
        return QueryResponse(
            answer=None,
            raw_chunks=[],
            query=question,
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=0.0,
        )

    def _low_confidence_response(
        self,
        question: str,
        results: List[RetrievalResult],
        retrieval_time_ms: float,
    ) -> QueryResponse:
        """Build a response when confidence is too low to generate."""
        return QueryResponse(
            answer=None,
            raw_chunks=results,
            query=question,
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=0.0,
        )
