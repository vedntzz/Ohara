"""
Tests for the storage layer and ingestion pipeline.

Validates embedder, vector store, BM25 store independently,
and the full pipeline end-to-end with sample_docs/.
"""

import os
import shutil
import tempfile
from datetime import datetime, timezone
from typing import List

import pytest

from src.models import (
    Chunk,
    ChunkMetadata,
    Document,
    RetrievalResult,
    SourceType,
)
from src.ingestion.pipeline import reset_ingestion_cache
from src.storage.bm25_store import BM25Store
from src.storage.embedder import embed_batch, embed_text
from src.storage.vector_store import VectorStore

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")


def _make_chunk(
    content: str, chunk_id: str = "", index: int = 0
) -> Chunk:
    """Helper to create a Chunk with embedding-ready defaults."""
    return Chunk(
        chunk_id=chunk_id or f"chunk-{index}",
        content=content,
        token_count=len(content.split()),
        source_document_id="doc-1",
        chunk_index=index,
        chunking_strategy="test",
        metadata=ChunkMetadata(
            source_type=SourceType.TEXT,
            source_path="test.txt",
            title="Test",
            last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
            chunk_index=index,
        ),
    )


def _make_chunks_with_embeddings(
    texts: List[str],
) -> List[Chunk]:
    """Create chunks and attach real embeddings."""
    chunks = [
        _make_chunk(t, chunk_id=f"chunk-{i}", index=i)
        for i, t in enumerate(texts)
    ]
    embeddings = embed_batch([c.content for c in chunks])
    for chunk, emb in zip(chunks, embeddings):
        chunk.embedding = emb
    return chunks


class TestEmbedder:
    """Tests for the embedding service."""

    def test_embed_text_returns_vector(self) -> None:
        """embed_text returns a list of floats."""
        vec = embed_text("Hello world")
        assert isinstance(vec, list)
        assert len(vec) == 384

    def test_embed_text_values_are_floats(self) -> None:
        """All embedding values are Python floats."""
        vec = embed_text("Test embedding")
        for v in vec:
            assert isinstance(v, float)

    def test_embed_batch_returns_multiple(self) -> None:
        """embed_batch returns one vector per input text."""
        texts = ["First text", "Second text", "Third text"]
        vecs = embed_batch(texts)
        assert len(vecs) == 3
        for v in vecs:
            assert len(v) == 384

    def test_similar_texts_closer(self) -> None:
        """Semantically similar texts have higher cosine similarity."""
        v1 = embed_text("Python programming language")
        v2 = embed_text("coding in Python")
        v3 = embed_text("chocolate cake recipe")

        sim_related = _cosine_sim(v1, v2)
        sim_unrelated = _cosine_sim(v1, v3)
        assert sim_related > sim_unrelated


class TestVectorStore:
    """Tests for the ChromaDB vector store."""

    @pytest.fixture(autouse=True)
    def setup_store(self, tmp_path) -> None:
        """Create a fresh vector store in a temp directory."""
        self.store = VectorStore(path=str(tmp_path / "chroma"))

    def test_add_and_search(self) -> None:
        """Added chunks are retrievable via search."""
        chunks = _make_chunks_with_embeddings(
            ["authentication with JWT tokens",
             "database migration guide",
             "user login and password security"]
        )
        self.store.add_chunks(chunks)

        query_emb = embed_text("JWT auth")
        results = self.store.search(query_emb, top_k=2)
        assert len(results) == 2
        assert isinstance(results[0], RetrievalResult)

    def test_search_relevance(self) -> None:
        """Most relevant chunk scores highest."""
        chunks = _make_chunks_with_embeddings(
            ["machine learning neural networks",
             "cooking pasta Italian recipe",
             "deep learning model training"]
        )
        self.store.add_chunks(chunks)

        query_emb = embed_text("AI and neural networks")
        results = self.store.search(query_emb, top_k=3)
        top_content = results[0].chunk.content
        assert "neural" in top_content or "learning" in top_content

    def test_get_chunk_by_id(self) -> None:
        """Retrieves a specific chunk by its ID."""
        chunks = _make_chunks_with_embeddings(["test content"])
        self.store.add_chunks(chunks)

        found = self.store.get_chunk_by_id("chunk-0")
        assert found is not None
        assert found.content == "test content"

    def test_get_chunk_by_id_not_found(self) -> None:
        """Returns None for a non-existent chunk ID."""
        found = self.store.get_chunk_by_id("nonexistent")
        assert found is None

    def test_get_parent_chunk(self) -> None:
        """Parent chunks are retrievable by ID."""
        parent = _make_chunk("parent context", chunk_id="parent-1")
        parent.metadata.is_parent = True
        parent.embedding = embed_text(parent.content)

        child = _make_chunk("child detail", chunk_id="child-1")
        child.metadata.parent_chunk_id = "parent-1"
        child.embedding = embed_text(child.content)

        self.store.add_chunks([parent, child])

        found = self.store.get_parent_chunk("parent-1")
        assert found is not None
        assert "parent context" in found.content

    def test_get_stats(self) -> None:
        """Stats reflect the number of stored chunks."""
        chunks = _make_chunks_with_embeddings(["a", "b", "c"])
        self.store.add_chunks(chunks)

        stats = self.store.get_stats()
        assert stats["total_chunks"] == 3
        assert stats["collection_name"] == "ohara_chunks"

    def test_clear(self) -> None:
        """Clear removes all chunks."""
        chunks = _make_chunks_with_embeddings(["test"])
        self.store.add_chunks(chunks)
        assert self.store.get_stats()["total_chunks"] == 1

        self.store.clear()
        assert self.store.get_stats()["total_chunks"] == 0

    def test_metadata_roundtrip(self) -> None:
        """Chunk metadata survives store and retrieval."""
        chunk = _make_chunk("test metadata", chunk_id="meta-1")
        chunk.metadata.section_hierarchy = ["H1", "H2"]
        chunk.metadata.parent_chunk_id = "parent-x"
        chunk.metadata.is_parent = False
        chunk.embedding = embed_text(chunk.content)

        self.store.add_chunks([chunk])
        found = self.store.get_chunk_by_id("meta-1")

        assert found is not None
        assert found.metadata.section_hierarchy == ["H1", "H2"]
        assert found.metadata.parent_chunk_id == "parent-x"
        assert found.metadata.is_parent is False
        assert found.metadata.source_type == SourceType.TEXT

    def test_empty_search(self) -> None:
        """Searching an empty store returns no results."""
        query_emb = embed_text("anything")
        results = self.store.search(query_emb, top_k=5)
        assert results == []


class TestBM25Store:
    """Tests for the BM25 keyword index."""

    def test_add_and_search(self) -> None:
        """Added chunks are findable by keyword search."""
        store = BM25Store()
        chunks = [
            _make_chunk("JWT authentication tokens", index=0),
            _make_chunk("database connection pooling", index=1),
            _make_chunk("user login with passwords", index=2),
        ]
        store.add_chunks(chunks)

        results = store.search("JWT authentication", top_k=2)
        assert len(results) >= 1
        assert "JWT" in results[0].chunk.content

    def test_search_returns_retrieval_results(self) -> None:
        """Results are proper RetrievalResult objects."""
        store = BM25Store()
        store.add_chunks([_make_chunk("test content")])

        results = store.search("test", top_k=1)
        assert len(results) == 1
        assert isinstance(results[0], RetrievalResult)
        assert results[0].retrieval_method == "bm25"

    def test_search_empty_store(self) -> None:
        """Searching an empty store returns empty list."""
        store = BM25Store()
        results = store.search("anything", top_k=5)
        assert results == []

    def test_save_and_load(self, tmp_path) -> None:
        """Index persists across save/load cycles."""
        store = BM25Store()
        # Need 3+ docs for BM25 IDF to produce nonzero scores
        chunks = [
            _make_chunk("machine learning algorithms", index=0),
            _make_chunk("web server configuration", index=1),
            _make_chunk("database connection pooling", index=2),
        ]
        store.add_chunks(chunks)

        path = str(tmp_path / "bm25.pkl")
        store.save(path)

        new_store = BM25Store()
        new_store.load(path)

        results = new_store.search("machine learning", top_k=1)
        assert len(results) == 1
        assert "machine" in results[0].chunk.content

    def test_clear(self) -> None:
        """Clear resets the index."""
        store = BM25Store()
        store.add_chunks([_make_chunk("test")])
        assert store.get_chunk_count() == 1

        store.clear()
        assert store.get_chunk_count() == 0

    def test_load_missing_file(self, tmp_path) -> None:
        """Loading a non-existent file is a no-op."""
        store = BM25Store()
        store.load(str(tmp_path / "missing.pkl"))
        assert store.get_chunk_count() == 0

    def test_bm25_scores_descending(self) -> None:
        """Results are sorted by score descending."""
        store = BM25Store()
        store.add_chunks([
            _make_chunk("python programming language", index=0),
            _make_chunk("java programming language", index=1),
            _make_chunk("cooking Italian pasta recipe", index=2),
        ])

        results = store.search("python programming", top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


class TestPipeline:
    """Tests for the full ingestion pipeline."""

    @pytest.fixture(autouse=True)
    def setup_stores(self, tmp_path) -> None:
        """Create fresh stores in a temp directory."""
        reset_ingestion_cache()
        self.vector_store = VectorStore(
            path=str(tmp_path / "chroma")
        )
        self.bm25_store = BM25Store()

    def test_ingest_markdown_file(self) -> None:
        """Ingesting a markdown file populates both stores."""
        from src.ingestion.pipeline import ingest_file

        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        result = ingest_file(
            path, self.vector_store, self.bm25_store
        )

        assert result["chunk_count"] > 0
        assert result["filename"] == "auth_architecture.md"
        assert self.vector_store.get_stats()["total_chunks"] > 0
        assert self.bm25_store.get_chunk_count() > 0

    def test_ingest_text_file(self) -> None:
        """Ingesting a text file works through the pipeline."""
        from src.ingestion.pipeline import ingest_file

        path = os.path.join(SAMPLE_DIR, "deployment_guide.txt")
        result = ingest_file(
            path, self.vector_store, self.bm25_store
        )

        assert result["chunk_count"] > 0
        assert result["filename"] == "deployment_guide.txt"

    def test_ingest_directory(self) -> None:
        """Ingesting a directory processes all supported files."""
        from src.ingestion.pipeline import ingest_directory

        result = ingest_directory(
            SAMPLE_DIR, self.vector_store, self.bm25_store
        )

        assert result["docs_processed"] >= 2
        assert result["total_chunks"] > 0
        assert len(result["per_doc"]) >= 2

    def test_pipeline_enables_search(self) -> None:
        """After ingestion, both stores return relevant results."""
        from src.ingestion.pipeline import ingest_file
        from src.storage.embedder import embed_text

        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        ingest_file(path, self.vector_store, self.bm25_store)

        # Vector search
        query_emb = embed_text("authentication")
        vec_results = self.vector_store.search(query_emb, top_k=3)
        assert len(vec_results) >= 1

        # BM25 search
        bm25_results = self.bm25_store.search("authentication", top_k=3)
        assert len(bm25_results) >= 1

    def test_pipeline_result_structure(self) -> None:
        """Pipeline result dict has all expected keys."""
        from src.ingestion.pipeline import ingest_file

        path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
        result = ingest_file(
            path, self.vector_store, self.bm25_store
        )

        assert "filename" in result
        assert "strategy" in result
        assert "chunk_count" in result
        assert "time_seconds" in result


def _cosine_sim(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
