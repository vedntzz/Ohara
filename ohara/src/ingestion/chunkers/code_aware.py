"""
Code-aware chunking strategy.

Keeps functions and classes as atomic units using tree-sitter for
Python and JavaScript. Falls back to regex for other languages.
For mixed prose+code Markdown, splits prose normally and keeps
code blocks intact as separate chunks.
"""

import re
from typing import List, Optional, Tuple

from src import config
from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.models import Chunk, ChunkMetadata, Document, SourceType

STRATEGY_NAME = "code_aware"

CODE_BLOCK_PATTERN = re.compile(
    r"```(\w*)\n(.*?)```", re.DOTALL
)

# Regex fallback patterns for function/class extraction
_FUNC_PATTERN = re.compile(
    r"(?:^|\n)((?:#[^\n]*\n|//[^\n]*\n|/\*.*?\*/\s*\n)*)"
    r"((?:def |function |async function |class )\S[^\n]*\n"
    r"(?:[ \t]+[^\n]*\n)*)",
    re.DOTALL,
)


def _try_import_tree_sitter() -> bool:
    """Check if tree-sitter and language bindings are available."""
    try:
        import tree_sitter  # noqa: F401
        import tree_sitter_python  # noqa: F401
        import tree_sitter_javascript  # noqa: F401
        return True
    except ImportError:
        return False


_HAS_TREE_SITTER = _try_import_tree_sitter()


class CodeAwareChunker(BaseChunker):
    """Chunks code files by function/class boundaries."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE_TOKENS,
    ) -> None:
        """
        Initialize with a target chunk size for prose sections.

        Args:
            chunk_size: Target tokens for prose chunks.
        """
        self.prose_chunker = RecursiveChunker(
            chunk_size=chunk_size, overlap=0
        )

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Chunk a document with code awareness.

        For code files, extracts functions/classes as whole chunks.
        For mixed docs, separates prose and code blocks.

        Args:
            document: The Document to chunk.

        Returns:
            List of Chunk objects preserving code boundaries.
        """
        if document.source_type == SourceType.CODE:
            return self._chunk_code_file(document)
        return self._chunk_mixed_document(document)

    def _chunk_code_file(self, document: Document) -> List[Chunk]:
        """
        Chunk a pure code file by function/class boundaries.

        Args:
            document: A code-type Document.

        Returns:
            List of Chunk objects, one per function/class.
        """
        lang = self._detect_language(document.source_path)
        segments = self._extract_code_segments(
            document.raw_content, lang
        )
        if not segments:
            segments = [document.raw_content]
        return self._build_chunks(segments, document)

    def _chunk_mixed_document(
        self, document: Document
    ) -> List[Chunk]:
        """
        Chunk a Markdown document with embedded code blocks.

        Splits prose with RecursiveChunker and keeps code blocks
        intact as separate chunks.

        Args:
            document: A Markdown/text Document with code blocks.

        Returns:
            List of Chunk objects with code blocks preserved.
        """
        parts = self._split_prose_and_code(document.raw_content)
        segments: List[str] = []

        for text, is_code in parts:
            if is_code:
                segments.append(text)
            else:
                prose_doc = Document(
                    id=document.id,
                    source_type=document.source_type,
                    source_path=document.source_path,
                    title=document.title,
                    raw_content=text,
                    last_modified=document.last_modified,
                )
                prose_chunks = self.prose_chunker.chunk(prose_doc)
                segments.extend(c.content for c in prose_chunks)

        return self._build_chunks(segments, document)

    def _split_prose_and_code(
        self, content: str
    ) -> List[Tuple[str, bool]]:
        """
        Split content into alternating (text, is_code) segments.

        Args:
            content: Raw document content.

        Returns:
            List of (text, is_code) tuples in document order.
        """
        parts: List[Tuple[str, bool]] = []
        last_end = 0

        for match in CODE_BLOCK_PATTERN.finditer(content):
            # Prose before the code block
            prose = content[last_end:match.start()].strip()
            if prose:
                parts.append((prose, False))
            # The code block itself (without the ``` fences)
            code = match.group(2).strip()
            if code:
                lang = match.group(1)
                header = f"[{lang}]" if lang else "[code]"
                parts.append((f"{header}\n{code}", True))
            last_end = match.end()

        # Trailing prose
        trailing = content[last_end:].strip()
        if trailing:
            parts.append((trailing, False))
        return parts

    def _detect_language(self, path: str) -> Optional[str]:
        """
        Detect programming language from file extension.

        Args:
            path: File path to examine.

        Returns:
            Language name or None if unknown.
        """
        ext_map = {
            ".py": "python",
            ".js": "javascript",
            ".jsx": "javascript",
            ".ts": "javascript",
            ".tsx": "javascript",
        }
        for ext, lang in ext_map.items():
            if path.endswith(ext):
                return lang
        return None

    def _extract_code_segments(
        self, source: str, lang: Optional[str]
    ) -> List[str]:
        """
        Extract function/class bodies from source code.

        Uses tree-sitter for Python/JavaScript when available,
        falls back to regex otherwise.

        Args:
            source: Raw source code.
            lang: Detected language name.

        Returns:
            List of code segment strings.
        """
        if _HAS_TREE_SITTER and lang in ("python", "javascript"):
            return self._extract_with_tree_sitter(source, lang)
        return self._extract_with_regex(source)

    def _extract_with_tree_sitter(
        self, source: str, lang: str
    ) -> List[str]:
        """
        Parse source with tree-sitter and extract top-level definitions.

        Attaches preceding comments/docstrings to each definition.

        Args:
            source: Raw source code.
            lang: Language name (python or javascript).

        Returns:
            List of code segments with attached comments.
        """
        from tree_sitter import Language, Parser

        if lang == "python":
            import tree_sitter_python as tspython
            ts_lang = Language(tspython.language())
            node_types = {
                "function_definition", "class_definition"
            }
        else:
            import tree_sitter_javascript as tsjs
            ts_lang = Language(tsjs.language())
            node_types = {
                "function_declaration",
                "class_declaration",
                "export_statement",
            }

        parser = Parser(ts_lang)
        tree = parser.parse(source.encode("utf-8"))

        segments: List[str] = []
        lines = source.split("\n")
        covered_lines: set = set()

        for node in tree.root_node.children:
            if node.type not in node_types:
                continue
            start = node.start_point[0]
            end = node.end_point[0]

            # Attach preceding comments
            comment_start = self._find_comment_start(
                lines, start
            )
            segment = "\n".join(lines[comment_start:end + 1])
            segments.append(segment)
            covered_lines.update(range(comment_start, end + 1))

        # Collect remaining top-level code not in any definition
        remaining = self._collect_remaining(lines, covered_lines)
        if remaining.strip():
            segments.insert(0, remaining)

        return segments

    def _find_comment_start(
        self, lines: List[str], def_line: int
    ) -> int:
        """
        Walk backwards to find the start of a comment block.

        Args:
            lines: All source lines.
            def_line: Line index of the definition.

        Returns:
            Line index where the comment block begins.
        """
        start = def_line
        for i in range(def_line - 1, -1, -1):
            stripped = lines[i].strip()
            if stripped.startswith("#") or stripped.startswith("//"):
                start = i
            elif stripped == "":
                continue
            else:
                break
        return start

    def _collect_remaining(
        self, lines: List[str], covered: set
    ) -> str:
        """
        Collect lines not covered by any extracted segment.

        Args:
            lines: All source lines.
            covered: Set of line indices already extracted.

        Returns:
            Joined string of uncovered lines.
        """
        remaining_lines = [
            lines[i] for i in range(len(lines))
            if i not in covered
        ]
        return "\n".join(remaining_lines)

    def _extract_with_regex(self, source: str) -> List[str]:
        """
        Fallback extraction using regex for unsupported languages.

        Args:
            source: Raw source code.

        Returns:
            List of code segments or the full source if no matches.
        """
        segments: List[str] = []
        for match in _FUNC_PATTERN.finditer(source):
            comment = match.group(1).strip()
            body = match.group(2).strip()
            if comment:
                segments.append(f"{comment}\n{body}")
            else:
                segments.append(body)
        return segments if segments else [source]

    def _build_chunks(
        self, segments: List[str], document: Document
    ) -> List[Chunk]:
        """
        Convert text segments into Chunk objects.

        Args:
            segments: List of code/prose segment strings.
            document: Source document for metadata.

        Returns:
            List of Chunk objects with sequential indices.
        """
        chunks: List[Chunk] = []
        for idx, text in enumerate(segments):
            if not text.strip():
                continue
            metadata = ChunkMetadata(
                source_type=document.source_type,
                source_path=document.source_path,
                title=document.title,
                last_modified=document.last_modified,
                chunk_index=idx,
            )
            chunk = Chunk(
                content=text,
                token_count=self._count_tokens(text),
                source_document_id=document.id,
                chunk_index=idx,
                chunking_strategy=STRATEGY_NAME,
                metadata=metadata,
            )
            chunks.append(chunk)
        return chunks
