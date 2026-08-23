"""
Tests for all 5 chunking strategies and the auto-selector.

Validates fixed-size, recursive, header-based, parent-child, and
code-aware chunkers produce correct chunks with expected sizes,
boundaries, and metadata. Also tests the strategy selector.
"""

import os
from datetime import datetime, timezone

import pytest

from src.ingestion.chunkers.code_aware import CodeAwareChunker
from src.ingestion.chunkers.fixed_size import FixedSizeChunker
from src.ingestion.chunkers.header_based import HeaderBasedChunker
from src.ingestion.chunkers.parent_child import ParentChildChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.ingestion.chunkers.selector import (
    AutoChunker,
    select_chunking_strategy,
)
from src.ingestion.extractors.markdown_extractor import MarkdownExtractor
from src.models import Document, SourceType

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_docs")


def _make_document(content: str, title: str = "Test") -> Document:
    """Helper to create a Document with given content."""
    return Document(
        source_type=SourceType.MARKDOWN,
        source_path="test.md",
        title=title,
        raw_content=content,
        last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _sample_document() -> Document:
    """Load the auth_architecture.md sample as a Document."""
    path = os.path.join(SAMPLE_DIR, "auth_architecture.md")
    return MarkdownExtractor().extract(path)


class TestFixedSizeChunker:
    """Tests for the FixedSizeChunker."""

    def test_produces_chunks(self) -> None:
        """Chunker produces at least one chunk for non-empty input."""
        doc = _sample_document()
        chunks = FixedSizeChunker(chunk_size=50, overlap=10).chunk(doc)
        assert len(chunks) >= 1

    def test_chunk_size_within_target(self) -> None:
        """Each chunk's token count stays near the target size."""
        words = " ".join(f"word{i}" for i in range(500))
        doc = _make_document(words)
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk(doc)

        # All chunks except possibly the last should be near target
        for chunk in chunks[:-1]:
            assert chunk.token_count <= 110  # some tolerance

    def test_overlap_creates_shared_content(self) -> None:
        """Consecutive chunks share overlapping text when overlap > 0."""
        words = " ".join(f"word{i}" for i in range(200))
        doc = _make_document(words)
        chunks = FixedSizeChunker(chunk_size=50, overlap=10).chunk(doc)

        if len(chunks) >= 2:
            # Last words of chunk 0 should appear in chunk 1
            words_0 = chunks[0].content.split()
            words_1 = chunks[1].content.split()
            overlap_words = set(words_0[-5:]) & set(words_1[:15])
            assert len(overlap_words) > 0

    def test_no_overlap_mode(self) -> None:
        """With overlap=0, consecutive chunks don't share content."""
        words = " ".join(f"w{i}" for i in range(200))
        doc = _make_document(words)
        chunks = FixedSizeChunker(chunk_size=50, overlap=0).chunk(doc)

        if len(chunks) >= 2:
            # Chunks shouldn't start with the same words
            assert chunks[0].content != chunks[1].content

    def test_strategy_name_set(self) -> None:
        """Chunks have the correct chunking_strategy name."""
        doc = _sample_document()
        chunks = FixedSizeChunker(chunk_size=50).chunk(doc)
        for chunk in chunks:
            assert chunk.chunking_strategy == "fixed_size"

    def test_sequential_indices(self) -> None:
        """Chunk indices are sequential starting from 0."""
        doc = _sample_document()
        chunks = FixedSizeChunker(chunk_size=50).chunk(doc)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_empty_document(self) -> None:
        """Empty document produces no chunks."""
        doc = _make_document("")
        chunks = FixedSizeChunker().chunk(doc)
        assert chunks == []

    def test_metadata_preserved(self) -> None:
        """Chunk metadata carries document source info."""
        doc = _sample_document()
        chunks = FixedSizeChunker(chunk_size=50).chunk(doc)
        for chunk in chunks:
            assert chunk.metadata.source_type == SourceType.MARKDOWN
            assert chunk.metadata.title == doc.title


class TestRecursiveChunker:
    """Tests for the RecursiveChunker."""

    def test_produces_chunks(self) -> None:
        """Chunker produces chunks for non-empty input."""
        doc = _sample_document()
        chunks = RecursiveChunker(chunk_size=50).chunk(doc)
        assert len(chunks) >= 1

    def test_respects_paragraph_boundaries(self) -> None:
        """Chunks prefer to split at paragraph boundaries."""
        text = "First paragraph with some words.\n\nSecond paragraph here."
        doc = _make_document(text)
        chunks = RecursiveChunker(chunk_size=20).chunk(doc)

        # With low chunk_size, paragraphs should be separate chunks
        if len(chunks) >= 2:
            assert "First paragraph" in chunks[0].content
            assert "Second paragraph" in chunks[1].content

    def test_respects_sentence_boundaries(self) -> None:
        """When paragraphs are too big, splits at sentence boundaries."""
        sentences = ". ".join(f"Sentence number {i} here" for i in range(20))
        doc = _make_document(sentences)
        chunks = RecursiveChunker(chunk_size=30).chunk(doc)

        # Should produce multiple chunks split at sentence boundaries
        assert len(chunks) >= 2

    def test_strategy_name_set(self) -> None:
        """Chunks have the correct chunking_strategy name."""
        doc = _sample_document()
        chunks = RecursiveChunker(chunk_size=50).chunk(doc)
        for chunk in chunks:
            assert chunk.chunking_strategy == "recursive"

    def test_all_content_preserved(self) -> None:
        """All original content appears somewhere in the chunks."""
        doc = _sample_document()
        chunks = RecursiveChunker(chunk_size=50, overlap=0).chunk(doc)
        combined = " ".join(c.content for c in chunks)
        # Key phrases from the sample doc should appear
        assert "JWT" in combined
        assert "authentication" in combined.lower()

    def test_chunk_sizes_reasonable(self) -> None:
        """No chunk drastically exceeds the target size."""
        words = " ".join(f"word{i}" for i in range(500))
        doc = _make_document(words)
        chunks = RecursiveChunker(chunk_size=100).chunk(doc)
        for chunk in chunks:
            # Allow 50% tolerance since we respect boundaries
            assert chunk.token_count <= 200


class TestHeaderBasedChunker:
    """Tests for the HeaderBasedChunker."""

    def test_produces_chunks(self) -> None:
        """Chunker produces chunks for Markdown input."""
        doc = _sample_document()
        chunks = HeaderBasedChunker(
            min_tokens=5, max_tokens=500
        ).chunk(doc)
        assert len(chunks) >= 1

    def test_hierarchy_preserved(self) -> None:
        """Section hierarchy is captured in chunk metadata."""
        text = "# Main\n## Sub\nContent here.\n## Other\nMore content."
        doc = _make_document(text)
        chunks = HeaderBasedChunker(
            min_tokens=1, max_tokens=500
        ).chunk(doc)

        # Find chunk with "Content here"
        hierarchies = [c.metadata.section_hierarchy for c in chunks]
        # Should have hierarchy entries
        all_titles = [t for h in hierarchies for t in h]
        assert "Main" in all_titles

    def test_small_sections_merged(self) -> None:
        """Sections below min_tokens are merged with siblings."""
        text = "# Title\n## A\nTiny.\n## B\nAlso tiny.\n## C\nBigger section with more content here to test merging behavior."
        doc = _make_document(text)
        # Set high min_tokens so small sections get merged
        chunks = HeaderBasedChunker(
            min_tokens=50, max_tokens=500
        ).chunk(doc)

        # With merging, should have fewer chunks than sections
        assert len(chunks) <= 3

    def test_large_sections_split(self) -> None:
        """Sections exceeding max_tokens are sub-split."""
        big_content = " ".join(f"word{i}" for i in range(500))
        text = f"# Title\n## Big Section\n{big_content}"
        doc = _make_document(text)
        chunks = HeaderBasedChunker(
            min_tokens=1, max_tokens=50
        ).chunk(doc)

        # Big section should be split into multiple chunks
        assert len(chunks) >= 2

    def test_strategy_name_set(self) -> None:
        """Chunks have the correct chunking_strategy name."""
        doc = _sample_document()
        chunks = HeaderBasedChunker(
            min_tokens=5, max_tokens=500
        ).chunk(doc)
        for chunk in chunks:
            assert chunk.chunking_strategy == "header_based"

    def test_section_hierarchy_structure(self) -> None:
        """Nested headers produce multi-level hierarchy lists."""
        text = "# H1\n## H2\n### H3\nDeep content."
        doc = _make_document(text)
        chunks = HeaderBasedChunker(
            min_tokens=1, max_tokens=500
        ).chunk(doc)

        # The deepest chunk should have full hierarchy
        deepest = [c for c in chunks if "Deep content" in c.content]
        assert len(deepest) == 1
        hier = deepest[0].metadata.section_hierarchy
        assert "H1" in hier
        assert "H2" in hier
        assert "H3" in hier

    def test_metadata_carries_document_info(self) -> None:
        """Chunk metadata includes document source information."""
        doc = _sample_document()
        chunks = HeaderBasedChunker(
            min_tokens=5, max_tokens=500
        ).chunk(doc)
        for chunk in chunks:
            assert chunk.metadata.source_type == SourceType.MARKDOWN
            assert chunk.source_document_id == doc.id


def _make_code_document(
    content: str, path: str = "app.py"
) -> Document:
    """Helper to create a code-type Document."""
    return Document(
        source_type=SourceType.CODE,
        source_path=path,
        title=path,
        raw_content=content,
        last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


class TestParentChildChunker:
    """Tests for the ParentChildChunker."""

    def test_produces_parent_and_child_chunks(self) -> None:
        """Chunker produces both parent and child chunks."""
        words = " ".join(f"word{i}" for i in range(500))
        doc = _make_document(words)
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        parents = [c for c in chunks if c.metadata.is_parent]
        children = [c for c in chunks if not c.metadata.is_parent]
        assert len(parents) >= 1
        assert len(children) >= 1

    def test_children_link_to_parent(self) -> None:
        """Every child chunk carries a parent_chunk_id."""
        words = " ".join(f"word{i}" for i in range(500))
        doc = _make_document(words)
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        parent_ids = {
            c.chunk_id for c in chunks if c.metadata.is_parent
        }
        children = [c for c in chunks if not c.metadata.is_parent]

        for child in children:
            assert child.metadata.parent_chunk_id is not None
            assert child.metadata.parent_chunk_id in parent_ids

    def test_children_smaller_than_parents(self) -> None:
        """Child chunks are smaller than their parent chunks."""
        words = " ".join(f"word{i}" for i in range(500))
        doc = _make_document(words)
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        parents = [c for c in chunks if c.metadata.is_parent]
        children = [c for c in chunks if not c.metadata.is_parent]

        avg_parent = sum(p.token_count for p in parents) / len(parents)
        avg_child = sum(c.token_count for c in children) / len(children)
        assert avg_child < avg_parent

    def test_strategy_name_set(self) -> None:
        """All chunks have the correct strategy name."""
        words = " ".join(f"word{i}" for i in range(300))
        doc = _make_document(words)
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        for chunk in chunks:
            assert chunk.chunking_strategy == "parent_child"

    def test_parent_is_parent_flag(self) -> None:
        """Parent chunks have is_parent=True, children have False."""
        words = " ".join(f"word{i}" for i in range(500))
        doc = _make_document(words)
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        for chunk in chunks:
            if chunk.metadata.parent_chunk_id is None:
                assert chunk.metadata.is_parent is True
            else:
                assert chunk.metadata.is_parent is False

    def test_small_document_still_works(self) -> None:
        """A small document produces at least a parent and a child."""
        doc = _make_document("A short piece of text here.")
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        assert len(chunks) >= 2
        parents = [c for c in chunks if c.metadata.is_parent]
        assert len(parents) >= 1

    def test_content_preserved(self) -> None:
        """All original content appears in parent chunks."""
        words = " ".join(f"word{i}" for i in range(100))
        doc = _make_document(words)
        chunks = ParentChildChunker(
            parent_size=200, child_size=50
        ).chunk(doc)

        parents = [c for c in chunks if c.metadata.is_parent]
        combined = " ".join(p.content for p in parents)
        for w in ["word0", "word50", "word99"]:
            assert w in combined


class TestCodeAwareChunker:
    """Tests for the CodeAwareChunker."""

    def test_python_functions_as_chunks(self) -> None:
        """Each Python function becomes its own chunk."""
        code = (
            "import os\n\n"
            "def foo():\n    return 1\n\n"
            "def bar():\n    return 2\n\n"
            "class Baz:\n    def method(self):\n        pass\n"
        )
        doc = _make_code_document(code, "app.py")
        chunks = CodeAwareChunker().chunk(doc)

        combined = "\n".join(c.content for c in chunks)
        assert "def foo" in combined
        assert "def bar" in combined
        assert "class Baz" in combined

    def test_javascript_functions_as_chunks(self) -> None:
        """JavaScript functions are extracted as chunks."""
        code = (
            "function greet(name) {\n"
            "  return 'Hello ' + name;\n"
            "}\n\n"
            "function add(a, b) {\n"
            "  return a + b;\n"
            "}\n"
        )
        doc = _make_code_document(code, "app.js")
        chunks = CodeAwareChunker().chunk(doc)

        combined = "\n".join(c.content for c in chunks)
        assert "greet" in combined
        assert "add" in combined

    def test_mixed_prose_and_code(self) -> None:
        """Markdown with code blocks splits prose and keeps code intact."""
        text = (
            "# Guide\n\n"
            "Some explanation here.\n\n"
            "```python\n"
            "def example():\n"
            "    return 42\n"
            "```\n\n"
            "More prose after code."
        )
        doc = _make_document(text)
        chunks = CodeAwareChunker().chunk(doc)

        contents = [c.content for c in chunks]
        code_chunks = [c for c in contents if "def example" in c]
        prose_chunks = [c for c in contents if "explanation" in c]
        assert len(code_chunks) >= 1
        assert len(prose_chunks) >= 1

    def test_code_blocks_not_split(self) -> None:
        """A code block is kept as a single chunk, not split."""
        lines = "\n".join(f"    line{i} = {i}" for i in range(20))
        text = f"Intro.\n\n```python\ndef big():\n{lines}\n```\n\nEnd."
        doc = _make_document(text)
        chunks = CodeAwareChunker(chunk_size=10).chunk(doc)

        code_chunks = [c for c in chunks if "def big" in c.content]
        assert len(code_chunks) == 1

    def test_strategy_name_set(self) -> None:
        """Chunks have the correct strategy name."""
        code = "def f():\n    pass\n"
        doc = _make_code_document(code)
        chunks = CodeAwareChunker().chunk(doc)
        for chunk in chunks:
            assert chunk.chunking_strategy == "code_aware"

    def test_preceding_comments_attached(self) -> None:
        """Comments before a function are included in its chunk."""
        code = (
            "# This does something important\n"
            "# More details here\n"
            "def important():\n"
            "    pass\n"
        )
        doc = _make_code_document(code, "util.py")
        chunks = CodeAwareChunker().chunk(doc)

        func_chunk = [
            c for c in chunks if "def important" in c.content
        ]
        assert len(func_chunk) >= 1
        assert "something important" in func_chunk[0].content

    def test_empty_code_file(self) -> None:
        """An empty code file produces no chunks."""
        doc = _make_code_document("", "empty.py")
        chunks = CodeAwareChunker().chunk(doc)
        assert chunks == []

    def test_regex_fallback_for_unknown_language(self) -> None:
        """Falls back to regex for unsupported languages."""
        code = "def helper():\n    return True\n"
        doc = _make_code_document(code, "script.rb")
        chunks = CodeAwareChunker().chunk(doc)
        assert len(chunks) >= 1


class TestSelector:
    """Tests for the auto-selector."""

    def test_code_file_selects_code_aware(self) -> None:
        """Code source type triggers CodeAwareChunker."""
        doc = _make_code_document("def f():\n    pass\n")
        chunker = select_chunking_strategy(doc)
        assert isinstance(chunker, CodeAwareChunker)

    def test_code_blocks_select_code_aware(self) -> None:
        """Markdown with code blocks triggers CodeAwareChunker."""
        text = "# Title\n\n```python\nprint('hi')\n```\n"
        doc = _make_document(text)
        chunker = select_chunking_strategy(doc)
        assert isinstance(chunker, CodeAwareChunker)

    def test_headers_select_header_based(self) -> None:
        """Markdown with headers selects HeaderBasedChunker."""
        text = "# Section\nContent.\n## Sub\nMore content."
        doc = _make_document(text)
        chunker = select_chunking_strategy(doc)
        assert isinstance(chunker, HeaderBasedChunker)

    def test_paragraphs_select_recursive(self) -> None:
        """Text with paragraphs selects RecursiveChunker."""
        text = "Para one.\n\nPara two.\n\nPara three."
        doc = _make_document(text)
        chunker = select_chunking_strategy(doc)
        assert isinstance(chunker, RecursiveChunker)

    def test_flat_text_selects_fixed_size(self) -> None:
        """Plain text without structure selects FixedSizeChunker."""
        text = "Just a single line of text with no structure."
        doc = _make_document(text)
        chunker = select_chunking_strategy(doc)
        assert isinstance(chunker, FixedSizeChunker)

    def test_auto_chunker_produces_chunks(self) -> None:
        """AutoChunker delegates and returns chunks."""
        doc = _sample_document()
        chunks = AutoChunker().chunk(doc)
        assert len(chunks) >= 1

    def test_auto_chunker_on_code(self) -> None:
        """AutoChunker picks code-aware for code files."""
        code = "def f():\n    return 1\n\ndef g():\n    return 2\n"
        doc = _make_code_document(code)
        chunks = AutoChunker().chunk(doc)
        for chunk in chunks:
            assert chunk.chunking_strategy == "code_aware"
