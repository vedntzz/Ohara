# Semantic chunker that splits text based on sentence embedding distance.
import re
import uuid
from typing import List
import numpy as np
from src import config
from src.ingestion.chunkers.base import BaseChunker
from src.models import Chunk, ChunkMetadata, Document
from src.storage.embedder import embed_batch

class SemanticChunker(BaseChunker):
    # Semantic chunker using cosine similarity between consecutive sentences.
    def __init__(self, threshold: float = config.SEMANTIC_SIMILARITY_THRESHOLD, max_tokens: int = config.CHUNK_SIZE_TOKENS):
        self.threshold = threshold
        self.max_tokens = max_tokens

    # Split a document into semantic chunks.
    def chunk(self, document: Document) -> List[Chunk]:
        sentences = self._split_into_sentences(document.raw_content)
        if not sentences:
            return []
        if len(sentences) == 1:
            return [self._create_chunk(document, sentences[0], 0)]
        split_points = self._find_semantic_split_points(sentences)
        grouped_texts = self._group_sentences(sentences, split_points)
        return [self._create_chunk(document, text, idx) for idx, text in enumerate(grouped_texts)]

    # Split raw text into clean non-empty sentences.
    def _split_into_sentences(self, text: str) -> List[str]:
        raw_splits = re.split(r'(?<=[.!?])\s+|\n\n+', text.strip())
        return [s.strip() for s in raw_splits if s.strip()]

    # Compute cosine similarities and identify split indices.
    def _find_semantic_split_points(self, sentences: List[str]) -> List[int]:
        embeddings = np.array(embed_batch(sentences))
        splits: List[int] = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            if sim < self.threshold:
                splits.append(i + 1)
        return splits

    # Compute cosine similarity between two 1D vectors.
    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    # Group sentences into chunks respecting split points and max token limits.
    def _group_sentences(self, sentences: List[str], split_points: List[int]) -> List[str]:
        chunks: List[str] = []
        curr: List[str] = []
        curr_tokens = 0
        for i, s in enumerate(sentences):
            s_tokens = self._count_tokens(s)
            if (i in split_points and curr) or (curr_tokens + s_tokens > self.max_tokens and curr):
                chunks.append(" ".join(curr))
                curr, curr_tokens = [], 0
            curr.append(s)
            curr_tokens += s_tokens
        if curr:
            chunks.append(" ".join(curr))
        return chunks

    # Build and return a Chunk instance with appropriate metadata.
    def _create_chunk(self, doc: Document, content: str, index: int) -> Chunk:
        meta = ChunkMetadata(
            source_type=doc.source_type,
            source_path=doc.source_path,
            title=doc.title,
            last_modified=doc.last_modified,
            chunk_index=index,
        )
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            content=content,
            token_count=self._count_tokens(content),
            source_document_id=doc.id,
            chunk_index=index,
            chunking_strategy="semantic",
            metadata=meta,
        )
