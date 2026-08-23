# Centralized configuration with environment variable overrides.
import os

# Helper to parse integer environment variables.
def _env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))

# Helper to parse float environment variables.
def _env_float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))

# Helper to parse string environment variables.
def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)

# Chunking settings
CHUNK_SIZE_TOKENS: int = _env_int("CHUNK_SIZE_TOKENS", 512)
CHUNK_OVERLAP: int = _env_int("CHUNK_OVERLAP", 50)
SMALL_CHUNK_SIZE: int = _env_int("SMALL_CHUNK_SIZE", 256)
PARENT_CHUNK_SIZE: int = _env_int("PARENT_CHUNK_SIZE", 1024)
MIN_SECTION_TOKENS: int = _env_int("MIN_SECTION_TOKENS", 100)
MAX_SECTION_TOKENS: int = _env_int("MAX_SECTION_TOKENS", 1000)
SEMANTIC_SIMILARITY_THRESHOLD: float = _env_float("SEMANTIC_SIMILARITY_THRESHOLD", 0.75)

# Embedding & Reranker models
EMBEDDING_MODEL: str = _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL: str = _env_str("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
NLI_MODEL: str = _env_str("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")

# Multi-Provider LLM configuration
LLM_PROVIDER: str = _env_str("LLM_PROVIDER", "deepseek").lower()
LLM_API_KEY: str = _env_str("LLM_API_KEY", os.getenv("DEEPSEEK_API_KEY", os.getenv("ANTHROPIC_API_KEY", "")))
LLM_BASE_URL: str = _env_str("LLM_BASE_URL", "")
LLM_MODEL: str = _env_str("LLM_MODEL", "deepseek-chat")
LLM_TEMPERATURE: float = _env_float("LLM_TEMPERATURE", 0.1)

# Backward-compatibility Anthropic aliases
ANTHROPIC_API_KEY: str = _env_str("ANTHROPIC_API_KEY", LLM_API_KEY)
ANTHROPIC_MODEL: str = _env_str("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

# Storage paths
CHROMADB_PATH: str = _env_str("CHROMADB_PATH", "./data/chromadb")
BM25_INDEX_PATH: str = _env_str("BM25_INDEX_PATH", "./data/bm25_index.pkl")
EXPERIMENTS_DIR: str = _env_str("EXPERIMENTS_DIR", "./experiments/runs")

# Retrieval top-k limits
TOP_K_BM25: int = _env_int("TOP_K_BM25", 20)
TOP_K_VECTOR: int = _env_int("TOP_K_VECTOR", 20)
TOP_K_RERANK: int = _env_int("TOP_K_RERANK", 5)

# Confidence and quality thresholds
CONFIDENCE_HIGH_THRESHOLD: float = _env_float("CONFIDENCE_HIGH_THRESHOLD", 0.8)
CONFIDENCE_LOW_THRESHOLD: float = _env_float("CONFIDENCE_LOW_THRESHOLD", 0.4)
STALENESS_WARNING_DAYS: int = _env_int("STALENESS_WARNING_DAYS", 180)

# Logging configuration
LOG_JSON: bool = os.getenv("LOG_JSON", "false").lower() == "true"
LOG_LEVEL: str = _env_str("LOG_LEVEL", "INFO")

# Ingestion limits & retry backoff
MAX_DOCUMENT_TOKENS: int = _env_int("MAX_DOCUMENT_TOKENS", 50000)
API_RETRY_ATTEMPTS: int = _env_int("API_RETRY_ATTEMPTS", 3)
API_RETRY_BACKOFF: float = _env_float("API_RETRY_BACKOFF", 1.0)
