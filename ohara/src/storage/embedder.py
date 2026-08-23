"""
Embedding service using sentence-transformers.

Loads the all-MiniLM-L6-v2 model as a singleton and provides
single-text and batched embedding methods.
"""

from typing import List, Optional

from loguru import logger

from src import config

_model = None


def _get_model():
    """Load and cache the sentence-transformer model as a singleton."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: {}", config.EMBEDDING_MODEL)
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed_text(text: str) -> List[float]:
    """
    Embed a single text string.

    Args:
        text: The text to embed.

    Returns:
        A 384-dimensional embedding vector.
    """
    model = _get_model()
    return model.encode(text, show_progress_bar=False).tolist()


def embed_batch(
    texts: List[str], batch_size: int = 32
) -> List[List[float]]:
    """
    Embed multiple texts in batches for efficiency.

    Args:
        texts: List of text strings to embed.
        batch_size: Number of texts per batch.

    Returns:
        List of embedding vectors, one per input text.
    """
    model = _get_model()
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=False
    )
    return [e.tolist() for e in embeddings]


def reset_model() -> None:
    """Reset the cached model (useful for testing)."""
    global _model
    _model = None
