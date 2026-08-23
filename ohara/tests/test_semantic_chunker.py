# Unit tests for SemanticChunker strategy.
from unittest.mock import patch
import pytest
from src.ingestion.chunkers.semantic import SemanticChunker
from src.models import Document, SourceType

class TestSemanticChunker:
    # Test semantic chunker initialization.
    def test_init_defaults(self):
        chunker = SemanticChunker(threshold=0.8, max_tokens=256)
        assert chunker.threshold == 0.8
        assert chunker.max_tokens == 256

    # Test chunking empty document returns empty list.
    def test_empty_document(self):
        doc = Document(source_type=SourceType.TEXT, source_path="empty.txt", title="Empty", raw_content="")
        chunker = SemanticChunker()
        chunks = chunker.chunk(doc)
        assert chunks == []

    # Test single sentence document produces single chunk.
    def test_single_sentence(self):
        doc = Document(source_type=SourceType.TEXT, source_path="single.txt", title="Single", raw_content="This is one sentence.")
        chunker = SemanticChunker()
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "This is one sentence."
        assert chunks[0].chunking_strategy == "semantic"

    # Test multi-sentence document splitting with mocked embeddings.
    @patch("src.ingestion.chunkers.semantic.embed_batch")
    def test_semantic_splitting(self, mock_embed):
        # Two distinct clusters of sentences
        mock_embed.return_value = [
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.99, 0.01],
        ]
        text = "Cats are small felines. They love milk. Quantum computers use qubits. They operate at millikelvin."
        doc = Document(source_type=SourceType.TEXT, source_path="test.txt", title="Test", raw_content=text)
        chunker = SemanticChunker(threshold=0.5)
        chunks = chunker.chunk(doc)
        assert len(chunks) == 2
        assert "felines" in chunks[0].content
        assert "qubits" in chunks[1].content
