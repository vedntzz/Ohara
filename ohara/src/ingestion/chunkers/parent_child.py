"""
Parent-child chunking strategy for context-rich retrieval.

Creates small chunks for precise search matching and links each to a
larger parent chunk that provides surrounding context. At retrieval
time the parent is returned to the LLM while the child drives ranking.
"""

from typing import List

from src import config
from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.models import Chunk, ChunkMetadata, Document

STRATEGY_NAME = "parent_child"


class ParentChildChunker(BaseChunker):
    """Produces paired parent and child chunks for two-level retrieval."""

    def __init__(
        self,
        parent_size: int = config.PARENT_CHUNK_SIZE,
        child_size: int = config.SMALL_CHUNK_SIZE,
    ) -> None:
        """
        Initialize with parent and child target sizes.

        Args:
            parent_size: Token target for parent (context) chunks.
            child_size: Token target for child (retrieval) chunks.
        """
        self.parent_chunker = RecursiveChunker(
            chunk_size=parent_size, overlap=0
        )
        self.child_chunker = RecursiveChunker(
            chunk_size=child_size, overlap=0
        )

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split document into parent chunks then sub-split into children.

        Returns both parent and child chunks. Each child carries the
        parent_chunk_id in its metadata; parents have is_parent=True.

        Args:
            document: The Document to chunk.

        Returns:
            List of parent and child Chunk objects.
        """
        parent_chunks = self._create_parents(document)
        all_chunks: List[Chunk] = []
        child_index = 0

        for parent in parent_chunks:
            parent.metadata.is_parent = True
            all_chunks.append(parent)

            children = self._split_parent(parent, document)
            for child in children:
                child.chunk_index = child_index
                child.metadata.chunk_index = child_index
                child.metadata.parent_chunk_id = parent.chunk_id
                child_index += 1
                all_chunks.append(child)

        return all_chunks

    def _create_parents(self, document: Document) -> List[Chunk]:
        """
        Create parent-sized chunks from the document.

        Args:
            document: Source document.

        Returns:
            List of parent Chunk objects.
        """
        parents = self.parent_chunker.chunk(document)
        for parent in parents:
            parent.chunking_strategy = STRATEGY_NAME
        return parents

    def _split_parent(
        self, parent: Chunk, document: Document
    ) -> List[Chunk]:
        """
        Sub-split a parent chunk into smaller child chunks.

        Args:
            parent: The parent Chunk to split.
            document: Original document for metadata.

        Returns:
            List of child Chunk objects linked to the parent.
        """
        child_doc = Document(
            id=document.id,
            source_type=document.source_type,
            source_path=document.source_path,
            title=document.title,
            raw_content=parent.content,
            last_modified=document.last_modified,
            metadata=document.metadata,
        )
        children = self.child_chunker.chunk(child_doc)
        for child in children:
            child.chunking_strategy = STRATEGY_NAME
        return children
