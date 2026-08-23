"""
BM25 keyword search index.

Maintains a rank-bm25 index alongside a parallel list of Chunk
objects for ID-based lookup after scoring.
"""

import os
import pickle
from typing import List, Optional

from loguru import logger
from rank_bm25 import BM25Okapi

from src import config
from src.models import Chunk, RetrievalResult


def _tokenize(text: str) -> List[str]:
    """Split text into lowercase tokens for BM25 indexing."""
    return text.lower().split()


class BM25Store:
    """BM25 keyword index backed by rank-bm25."""

    def __init__(self) -> None:
        """Initialize an empty BM25 index."""
        self._chunks: List[Chunk] = []
        self._tokenized: List[List[str]] = []
        self._index: Optional[BM25Okapi] = None

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """
        Tokenize and add chunks to the BM25 index.

        Args:
            chunks: List of Chunk objects to index.
        """
        for chunk in chunks:
            tokens = _tokenize(chunk.content)
            self._chunks.append(chunk)
            self._tokenized.append(tokens)

        self._rebuild_index()
        logger.info("BM25 index now has {} chunks", len(self._chunks))

    def search(
        self, query: str, top_k: int = 10
    ) -> List[RetrievalResult]:
        """
        Search the index using BM25 scoring.

        Args:
            query: The search query string.
            top_k: Number of results to return.

        Returns:
            List of RetrievalResult sorted by BM25 score.
        """
        if self._index is None or not self._chunks:
            return []

        tokens = _tokenize(query)
        scores = self._index.get_scores(tokens)

        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        # Skip docs with no query-term overlap (score equals min)
        min_score = float(min(scores)) if len(scores) > 0 else 0.0

        results: List[RetrievalResult] = []
        for idx, score in ranked:
            if float(score) == min_score and len(self._chunks) > 1:
                continue
            results.append(
                RetrievalResult(
                    chunk=self._chunks[idx],
                    score=float(score),
                    retrieval_method="bm25",
                )
            )
        return results

    def get_chunk_count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    def save(self, path: str = config.BM25_INDEX_PATH) -> None:
        """
        Persist the index and chunks to disk via pickle.

        Args:
            path: File path for the pickle file.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "chunks": self._chunks,
            "tokenized": self._tokenized,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info("BM25 index saved to {}", path)

    def load(self, path: str = config.BM25_INDEX_PATH) -> None:
        """
        Load a previously saved index from disk.

        Args:
            path: File path for the pickle file.
        """
        if not os.path.exists(path):
            logger.warning("BM25 index not found at {}", path)
            return

        with open(path, "rb") as f:
            data = pickle.load(f)

        self._chunks = data["chunks"]
        self._tokenized = data["tokenized"]
        self._rebuild_index()
        logger.info(
            "BM25 index loaded: {} chunks from {}",
            len(self._chunks), path,
        )

    def clear(self) -> None:
        """Reset the index to empty."""
        self._chunks = []
        self._tokenized = []
        self._index = None

    def _rebuild_index(self) -> None:
        """Rebuild the BM25 index from current tokenized corpus."""
        if self._tokenized:
            self._index = BM25Okapi(self._tokenized)
        else:
            self._index = None
