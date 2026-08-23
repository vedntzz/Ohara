"""
ChromaDB vector store wrapper.

Provides persistent storage for chunk embeddings with metadata,
supporting similarity search and parent-child chunk lookups.
"""

from typing import Dict, List, Optional

import chromadb
from loguru import logger

from src import config
from src.models import Chunk, ChunkMetadata, RetrievalResult, SourceType


class VectorStore:
    """Persistent ChromaDB-backed vector store for chunks."""

    def __init__(self, path: str = config.CHROMADB_PATH) -> None:
        """
        Initialize or load a persistent ChromaDB collection.

        Args:
            path: Directory path for ChromaDB persistence.
        """
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name="ohara_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """
        Store chunks with their embeddings and metadata.

        Args:
            chunks: List of Chunk objects with embeddings set.
        """
        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        embeddings = [c.embedding for c in chunks if c.embedding]
        metadatas = [self._chunk_to_metadata(c) for c in chunks]

        if len(embeddings) != len(chunks):
            logger.warning(
                "Some chunks missing embeddings: {}/{}",
                len(embeddings), len(chunks),
            )
            return

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Added {} chunks to vector store", len(chunks))

    def search(
        self, query_embedding: List[float], top_k: int = 10
    ) -> List[RetrievalResult]:
        """
        Search for similar chunks by embedding.

        Args:
            query_embedding: Query vector to search against.
            top_k: Number of results to return.

        Returns:
            List of RetrievalResult sorted by similarity.
        """
        count = self.collection.count()
        if count == 0:
            return []
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
        )
        return self._parse_results(results)

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """
        Retrieve a single chunk by its ID.

        Args:
            chunk_id: The chunk's unique identifier.

        Returns:
            The Chunk object, or None if not found.
        """
        results = self.collection.get(
            ids=[chunk_id], include=["documents", "metadatas", "embeddings"]
        )
        if not results["ids"]:
            return None
        return self._reconstruct_chunk(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["embeddings"][0] if results["embeddings"] is not None and len(results["embeddings"]) > 0 else None,
        )

    def get_parent_chunk(
        self, parent_id: str
    ) -> Optional[Chunk]:
        """
        Retrieve a parent chunk by its ID for parent-child retrieval.

        Args:
            parent_id: The parent chunk's unique identifier.

        Returns:
            The parent Chunk object, or None if not found.
        """
        return self.get_chunk_by_id(parent_id)

    def get_stats(self) -> Dict:
        """
        Return collection statistics.

        Returns:
            Dict with total_chunks and collection name.
        """
        return {
            "total_chunks": self.collection.count(),
            "collection_name": self.collection.name,
        }

    def clear(self) -> None:
        """Delete all chunks from the collection."""
        self.client.delete_collection("ohara_chunks")
        self.collection = self.client.get_or_create_collection(
            name="ohara_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector store cleared")

    def _chunk_to_metadata(self, chunk: Chunk) -> Dict:
        """
        Convert chunk metadata to a flat dict for ChromaDB storage.

        Args:
            chunk: The Chunk to extract metadata from.

        Returns:
            Flat dict of string/int/float values.
        """
        meta = chunk.metadata
        return {
            "source_type": meta.source_type.value,
            "source_path": meta.source_path,
            "title": meta.title,
            "section_hierarchy": "|".join(meta.section_hierarchy),
            "last_modified": meta.last_modified.isoformat(),
            "chunk_index": meta.chunk_index,
            "parent_chunk_id": meta.parent_chunk_id or "",
            "is_parent": meta.is_parent,
            "token_count": chunk.token_count,
            "source_document_id": chunk.source_document_id,
            "chunking_strategy": chunk.chunking_strategy,
        }

    def _parse_results(self, results: dict) -> List[RetrievalResult]:
        """
        Convert ChromaDB query results to RetrievalResult objects.

        Args:
            results: Raw ChromaDB query response.

        Returns:
            List of RetrievalResult objects.
        """
        retrieval_results: List[RetrievalResult] = []
        if not results["ids"] or not results["ids"][0]:
            return retrieval_results

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for i, chunk_id in enumerate(ids):
            chunk = self._reconstruct_chunk(
                chunk_id, docs[i], metas[i], None
            )
            score = 1.0 - distances[i]
            retrieval_results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    retrieval_method="vector",
                )
            )
        return retrieval_results

    def _reconstruct_chunk(
        self,
        chunk_id: str,
        content: str,
        meta: Dict,
        embedding: Optional[List[float]],
    ) -> Chunk:
        """
        Rebuild a Chunk object from stored components.

        Args:
            chunk_id: The chunk's unique identifier.
            content: The chunk text content.
            meta: Flat metadata dict from ChromaDB.
            embedding: Optional embedding vector.

        Returns:
            Reconstructed Chunk object.
        """
        hierarchy = meta.get("section_hierarchy", "")
        hierarchy_list = hierarchy.split("|") if hierarchy else []
        parent_id = meta.get("parent_chunk_id", "") or None

        chunk_metadata = ChunkMetadata(
            source_type=SourceType(meta["source_type"]),
            source_path=meta["source_path"],
            title=meta["title"],
            section_hierarchy=hierarchy_list,
            last_modified=meta["last_modified"],
            chunk_index=meta.get("chunk_index", 0),
            parent_chunk_id=parent_id,
            is_parent=meta.get("is_parent", False),
        )
        return Chunk(
            chunk_id=chunk_id,
            content=content,
            token_count=meta.get("token_count", 0),
            source_document_id=meta.get("source_document_id", ""),
            chunk_index=meta.get("chunk_index", 0),
            chunking_strategy=meta.get("chunking_strategy", ""),
            metadata=chunk_metadata,
            embedding=embedding,
        )
