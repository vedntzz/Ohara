"""
Tests for the generation layer.

Validates citation parsing, confidence scoring, staleness detection,
faithfulness scoring (with real NLI model), generator (mocked),
and the full QueryPipeline (mocked).
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.generation.citation_parser import parse_citations
from src.generation.confidence import calculate_confidence
from src.generation.faithfulness import score_faithfulness
from src.generation.generator import generate, reset_client
from src.generation.staleness import check_staleness
from src.models import (
    Chunk,
    ChunkMetadata,
    Citation,
    RetrievalResult,
    SourceType,
)


# --- Helpers ---


def _make_result(
    content: str,
    chunk_id: str = "",
    index: int = 0,
    score: float = 0.8,
    source_path: str = "test.txt",
    section_hierarchy: Optional[List[str]] = None,
    last_modified: Optional[datetime] = None,
) -> RetrievalResult:
    """Create a RetrievalResult with sensible defaults."""
    return RetrievalResult(
        chunk=Chunk(
            chunk_id=chunk_id or f"chunk-{index}",
            content=content,
            token_count=len(content.split()),
            source_document_id="doc-1",
            chunk_index=index,
            chunking_strategy="test",
            metadata=ChunkMetadata(
                source_type=SourceType.TEXT,
                source_path=source_path,
                title="Test",
                section_hierarchy=section_hierarchy or [],
                last_modified=last_modified or datetime(2026, 1, 1, tzinfo=timezone.utc),
                chunk_index=index,
            ),
        ),
        score=score,
        retrieval_method="test",
    )


# --- Citation Parser Tests ---


class TestCitationParser:
    """Tests for citation parsing logic."""

    def test_single_citation(self):
        """Parse a single citation marker."""
        chunks = [_make_result("Some content", chunk_id="abc-123")]
        text = "The system uses JWT tokens. [SOURCE: abc-123]"
        cleaned, citations = parse_citations(text, chunks)
        assert len(citations) == 1
        assert citations[0].chunk_id == "abc-123"
        assert "[SOURCE:" not in cleaned

    def test_multiple_citations(self):
        """Parse multiple citation markers."""
        chunks = [
            _make_result("Content A", chunk_id="id-1"),
            _make_result("Content B", chunk_id="id-2"),
        ]
        text = "Fact one. [SOURCE: id-1] Fact two. [SOURCE: id-2]"
        cleaned, citations = parse_citations(text, chunks)
        assert len(citations) == 2
        assert {c.chunk_id for c in citations} == {"id-1", "id-2"}

    def test_orphan_citation_dropped(self):
        """Citations referencing unknown chunk IDs are dropped."""
        chunks = [_make_result("Content", chunk_id="known-id")]
        text = "A claim. [SOURCE: known-id] Another. [SOURCE: unknown-id]"
        _, citations = parse_citations(text, chunks)
        assert len(citations) == 1
        assert citations[0].chunk_id == "known-id"

    def test_claim_extraction(self):
        """Claim text is the sentence before the marker."""
        chunks = [_make_result("Content", chunk_id="c1")]
        text = "First sentence. The second sentence. [SOURCE: c1]"
        _, citations = parse_citations(text, chunks)
        assert citations[0].claim_text == "The second sentence."

    def test_metadata_mapping(self):
        """Source path and section hierarchy come from chunk metadata."""
        chunks = [_make_result(
            "Content", chunk_id="c1",
            source_path="docs/api.md",
            section_hierarchy=["API", "Auth"],
        )]
        text = "A fact. [SOURCE: c1]"
        _, citations = parse_citations(text, chunks)
        assert citations[0].source_path == "docs/api.md"
        assert citations[0].section_hierarchy == ["API", "Auth"]

    def test_empty_input(self):
        """Empty text returns empty results."""
        cleaned, citations = parse_citations("", [])
        assert cleaned == ""
        assert citations == []

    def test_no_citations_in_text(self):
        """Text without markers returns cleaned text and no citations."""
        cleaned, citations = parse_citations("Just plain text.", [])
        assert cleaned == "Just plain text."
        assert citations == []

    def test_whitespace_in_marker(self):
        """Handles extra whitespace in citation markers."""
        chunks = [_make_result("Content", chunk_id="c1")]
        text = "A fact. [SOURCE:   c1  ]"
        _, citations = parse_citations(text, chunks)
        assert len(citations) == 1
        assert citations[0].chunk_id == "c1"


# --- Confidence Tests ---


class TestConfidence:
    """Tests for confidence scoring."""

    def test_high_confidence(self):
        """High scores and diversity yield HIGH confidence."""
        results = [
            _make_result("a", score=0.95, source_path="a.txt"),
            _make_result("b", score=0.90, source_path="b.txt"),
            _make_result("c", score=0.88, source_path="c.txt"),
        ]
        score, label = calculate_confidence(results, faithfulness_score=0.95)
        assert label == "HIGH"
        assert score >= 0.8

    def test_low_confidence(self):
        """Low scores yield LOW confidence."""
        results = [_make_result("a", score=0.1, source_path="a.txt")]
        score, label = calculate_confidence(results)
        assert label == "LOW"
        assert score < 0.4

    def test_medium_confidence(self):
        """Moderate scores yield MEDIUM confidence."""
        results = [
            _make_result("a", score=0.6, source_path="a.txt"),
            _make_result("b", score=0.5, source_path="b.txt"),
        ]
        score, label = calculate_confidence(results)
        assert label == "MEDIUM"

    def test_with_faithfulness(self):
        """Faithfulness score changes the weighting."""
        results = [
            _make_result("a", score=0.7, source_path="a.txt"),
            _make_result("b", score=0.7, source_path="b.txt"),
            _make_result("c", score=0.7, source_path="c.txt"),
        ]
        _, label_without = calculate_confidence(results)
        score_with, _ = calculate_confidence(results, faithfulness_score=1.0)
        # With perfect faithfulness, score should be boosted
        assert score_with > 0.7

    def test_diversity_boost(self):
        """More unique sources increase confidence."""
        single = [_make_result("a", score=0.7, source_path="same.txt", index=i) for i in range(3)]
        diverse = [
            _make_result("a", score=0.7, source_path="a.txt"),
            _make_result("b", score=0.7, source_path="b.txt"),
            _make_result("c", score=0.7, source_path="c.txt"),
        ]
        score_single, _ = calculate_confidence(single)
        score_diverse, _ = calculate_confidence(diverse)
        assert score_diverse > score_single

    def test_empty_results(self):
        """Empty results yield LOW confidence."""
        score, label = calculate_confidence([])
        assert label == "LOW"
        assert score == 0.0


# --- Staleness Tests ---


class TestStaleness:
    """Tests for staleness detection."""

    def test_fresh_chunks_return_none(self):
        """Recent chunks produce no warning."""
        results = [_make_result("a", last_modified=datetime.now())]
        assert check_staleness(results) is None

    def test_stale_chunks_return_warning(self):
        """Old chunks produce a staleness warning."""
        old_date = datetime.now() - timedelta(days=365)
        results = [_make_result("a", last_modified=old_date, source_path="old.txt")]
        warning = check_staleness(results)
        assert warning is not None
        assert "old.txt" in warning

    def test_mixed_fresh_and_stale(self):
        """Warning only includes stale sources."""
        fresh = _make_result("a", last_modified=datetime.now(), source_path="fresh.txt")
        stale = _make_result("b", last_modified=datetime(2020, 1, 1), source_path="stale.txt")
        warning = check_staleness([fresh, stale])
        assert warning is not None
        assert "stale.txt" in warning
        assert "fresh.txt" not in warning

    def test_warning_contains_paths(self):
        """Warning message lists all stale source paths."""
        old = datetime(2020, 1, 1)
        results = [
            _make_result("a", last_modified=old, source_path="a.txt"),
            _make_result("b", last_modified=old, source_path="b.txt"),
        ]
        warning = check_staleness(results)
        assert "a.txt" in warning
        assert "b.txt" in warning


# --- Faithfulness Tests (real NLI model) ---


class TestFaithfulness:
    """Tests for NLI-based faithfulness scoring."""

    def test_supported_claim_scores_high(self):
        """A claim clearly supported by the source scores high."""
        chunks = [_make_result(
            "Python is a programming language created by Guido van Rossum."
        )]
        score, flagged = score_faithfulness(
            "Python is a programming language.", chunks
        )
        assert score >= 0.5
        assert len(flagged) == 0

    def test_unsupported_claim_flagged(self):
        """A claim not in the source is flagged."""
        chunks = [_make_result("The sky is blue and water is wet.")]
        score, flagged = score_faithfulness(
            "Quantum computing will replace classical computers by 2030.",
            chunks,
        )
        assert len(flagged) > 0

    def test_all_supported_perfect_score(self):
        """When all claims are supported, score is 1.0."""
        chunks = [_make_result(
            "The API uses JWT tokens for authentication. "
            "Tokens expire after 24 hours."
        )]
        score, flagged = score_faithfulness(
            "The API uses JWT tokens for authentication. "
            "Tokens expire after 24 hours.",
            chunks,
        )
        assert score == 1.0
        assert flagged == []

    def test_empty_answer_returns_perfect(self):
        """Empty answer text returns perfect faithfulness."""
        score, flagged = score_faithfulness("", [])
        assert score == 1.0
        assert flagged == []


# --- Generator Tests (mocked) ---


class TestGenerator:
    """Tests for LLM generation with mocked Anthropic client."""

    def setup_method(self):
        """Reset the client singleton before each test."""
        reset_client()

    @patch("src.generation.generator._get_client")
    def test_api_called_correctly(self, mock_get_client):
        """Generate calls the API with correct parameters."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Answer [SOURCE: c1]")]
        mock_client.messages.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        chunks = [_make_result("Content here", chunk_id="c1")]
        result = generate("What is X?", chunks)

        assert "Answer" in result
        mock_client.messages.create.assert_called_once()
        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["max_tokens"] == 1024

    @patch("src.generation.generator._get_client")
    def test_context_includes_chunks(self, mock_get_client):
        """The context block sent to the API includes chunk content."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Generated answer")]
        mock_client.messages.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        chunks = [_make_result("Unique chunk content XYZ", chunk_id="c1")]
        generate("question", chunks)

        call_kwargs = mock_client.messages.create.call_args[1]
        user_msg = call_kwargs["messages"][0]["content"]
        assert "Unique chunk content XYZ" in user_msg
        assert "c1" in user_msg

    @patch("src.generation.generator._get_client")
    def test_api_error_handled(self, mock_get_client):
        """API errors return a fallback string."""
        import anthropic
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = anthropic.APIError(
            message="Service unavailable",
            request=MagicMock(),
            body=None,
        )
        mock_get_client.return_value = mock_client

        result = generate("question", [_make_result("content")])
        assert "error" in result.lower()

    @patch("src.generation.generator._get_client")
    def test_auth_error_handled(self, mock_get_client):
        """Authentication errors return a specific message."""
        import anthropic
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = anthropic.AuthenticationError(
            message="Invalid API key",
            response=MagicMock(status_code=401),
            body=None,
        )
        mock_get_client.return_value = mock_client

        result = generate("question", [_make_result("content")])
        assert "authenticate" in result.lower()


# --- QueryPipeline Tests (mocked) ---


class TestQueryPipeline:
    """Tests for the full query pipeline with mocked LLM."""

    def setup_method(self):
        """Reset generator client before each test."""
        reset_client()

    @patch("src.query_pipeline.score_faithfulness", return_value=(0.9, []))
    @patch("src.query_pipeline.calculate_confidence")
    @patch("src.generation.generator._get_client")
    def test_full_pipeline_returns_response(
        self, mock_get_client, mock_confidence, mock_faith
    ):
        """Full pipeline returns a QueryResponse with answer."""
        # First call = pre-gen check (must not be LOW), second = final
        mock_confidence.side_effect = [(0.7, "MEDIUM"), (0.85, "HIGH")]
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(
            text="The API uses JWT tokens. [SOURCE: chunk-0]"
        )]
        mock_client.messages.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            from src.ingestion.pipeline import ingest_directory, reset_ingestion_cache
            from src.query_pipeline import QueryPipeline
            from src.storage.bm25_store import BM25Store
            from src.storage.vector_store import VectorStore

            reset_ingestion_cache()
            sample_dir = os.path.join(
                os.path.dirname(__file__), "..", "sample_docs"
            )
            vs = VectorStore(path=os.path.join(tmpdir, "chromadb"))
            bm25 = BM25Store()
            ingest_directory(sample_dir, vs, bm25)

            pipeline = QueryPipeline(vs, bm25)
            response = pipeline.query("How does authentication work?")

            assert response.query == "How does authentication work?"
            assert response.retrieval_time_ms > 0
            assert response.answer is not None
            assert response.answer.confidence in ("HIGH", "MEDIUM", "LOW")

    @patch("src.query_pipeline.score_faithfulness", return_value=(0.8, []))
    @patch("src.query_pipeline.calculate_confidence")
    @patch("src.generation.generator._get_client")
    def test_timing_fields_populated(
        self, mock_get_client, mock_confidence, mock_faith
    ):
        """Both timing fields are populated in the response."""
        mock_confidence.side_effect = [(0.6, "MEDIUM"), (0.75, "MEDIUM")]
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Answer text here.")]
        mock_client.messages.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            from src.ingestion.pipeline import ingest_directory, reset_ingestion_cache
            from src.query_pipeline import QueryPipeline
            from src.storage.bm25_store import BM25Store
            from src.storage.vector_store import VectorStore

            reset_ingestion_cache()
            sample_dir = os.path.join(
                os.path.dirname(__file__), "..", "sample_docs"
            )
            vs = VectorStore(path=os.path.join(tmpdir, "chromadb"))
            bm25 = BM25Store()
            ingest_directory(sample_dir, vs, bm25)

            pipeline = QueryPipeline(vs, bm25)
            response = pipeline.query("What is deployment?")

            assert response.retrieval_time_ms >= 0
            assert response.generation_time_ms >= 0
