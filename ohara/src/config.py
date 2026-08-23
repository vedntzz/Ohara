"""
Centralized configuration for Ohara.

All tunable parameters live here with environment variable overrides.
Access via module-level constants (e.g. config.CHUNK_SIZE_TOKENS).
"""

import os


def _env_int(key: str, default: int) -> int:
    """Read an integer from env, falling back to default."""
    return int(os.getenv(key, str(default)))


def _env_float(key: str, default: float) -> float:
    """Read a float from env, falling back to default."""
    return float(os.getenv(key, str(default)))


def _env_str(key: str, default: str) -> str:
    """Read a string from env, falling back to default."""
    return os.getenv(key, default)


# --- Chunking ---
CHUNK_SIZE_TOKENS: int = _env_int("CHUNK_SIZE_TOKENS", 512)
CHUNK_OVERLAP: int = _env_int("CHUNK_OVERLAP", 50)
SMALL_CHUNK_SIZE: int = _env_int("SMALL_CHUNK_SIZE", 256)
PARENT_CHUNK_SIZE: int = _env_int("PARENT_CHUNK_SIZE", 1024)
MIN_SECTION_TOKENS: int = _env_int("MIN_SECTION_TOKENS", 100)
MAX_SECTION_TOKENS: int = _env_int("MAX_SECTION_TOKENS", 1000)

# --- Models ---
EMBEDDING_MODEL: str = _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL: str = _env_str(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
NLI_MODEL: str = _env_str(
    "NLI_MODEL", "cross-encoder/nli-deberta-v3-base"
)
ANTHROPIC_API_KEY: str = _env_str("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL: str = _env_str(
    "ANTHROPIC_MODEL", "claude-sonnet-4-20250514"
)

# --- Storage ---
CHROMADB_PATH: str = _env_str("CHROMADB_PATH", "./data/chromadb")
BM25_INDEX_PATH: str = _env_str("BM25_INDEX_PATH", "./data/bm25_index.pkl")

# --- Retrieval ---
TOP_K_BM25: int = _env_int("TOP_K_BM25", 20)
TOP_K_VECTOR: int = _env_int("TOP_K_VECTOR", 20)
TOP_K_RERANK: int = _env_int("TOP_K_RERANK", 5)

# --- Confidence / Quality ---
CONFIDENCE_HIGH_THRESHOLD: float = _env_float(
    "CONFIDENCE_HIGH_THRESHOLD", 0.8
)
CONFIDENCE_LOW_THRESHOLD: float = _env_float(
    "CONFIDENCE_LOW_THRESHOLD", 0.4
)
STALENESS_WARNING_DAYS: int = _env_int("STALENESS_WARNING_DAYS", 180)

# --- Logging ---
LOG_JSON: bool = os.getenv("LOG_JSON", "false").lower() == "true"
LOG_LEVEL: str = _env_str("LOG_LEVEL", "INFO")

# --- Ingestion ---
MAX_DOCUMENT_TOKENS: int = _env_int("MAX_DOCUMENT_TOKENS", 50000)
API_RETRY_ATTEMPTS: int = _env_int("API_RETRY_ATTEMPTS", 3)
API_RETRY_BACKOFF: float = _env_float("API_RETRY_BACKOFF", 1.0)
