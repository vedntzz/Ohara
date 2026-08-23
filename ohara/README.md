# Ohara

**AI-powered internal documentation search with hallucination prevention.**

Ohara is a RAG (Retrieval-Augmented Generation) search engine that ingests your company docs, retrieves relevant chunks via hybrid search, and generates cited answers using Claude — with built-in faithfulness scoring to flag unsupported claims.

## Architecture

```
                         Ohara Pipeline
  ┌─────────────────────────────────────────────────────────────┐
  │                                                             │
  │   INGESTION                                                 │
  │   ─────────                                                 │
  │   Source File (.md, .txt, .pdf, .py, .js)                   │
  │       │                                                     │
  │       ▼                                                     │
  │   Extractor (markdown / text / pdf / web / code)            │
  │       │                                                     │
  │       ▼                                                     │
  │   Chunker (auto-selected from 5 strategies)                 │
  │   ┌──────────┬────────────┬────────────┬──────────┐         │
  │   │ Fixed    │ Recursive  │ Header     │ Parent   │ Code    │
  │   │ Size     │            │ Based      │ Child    │ Aware   │
  │   └──────────┴────────────┴────────────┴──────────┘         │
  │       │                                                     │
  │       ▼                                                     │
  │   Embedder (all-MiniLM-L6-v2, 384-dim)                     │
  │       │                                                     │
  │       ├──▶ ChromaDB (vector store, cosine similarity)       │
  │       └──▶ BM25 Index (keyword store, Okapi BM25)           │
  │                                                             │
  ├─────────────────────────────────────────────────────────────┤
  │                                                             │
  │   RETRIEVAL + GENERATION                                    │
  │   ────────────────────────                                  │
  │   User Query                                                │
  │       │                                                     │
  │       ├──▶ BM25 Retriever (keyword matching)                │
  │       └──▶ Vector Retriever (semantic similarity)           │
  │               │                                             │
  │               ▼                                             │
  │       Reciprocal Rank Fusion (RRF, k=60)                    │
  │               │                                             │
  │               ▼                                             │
  │       Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)      │
  │               │                                             │
  │               ▼                                             │
  │       Confidence Gate (HIGH / MEDIUM / LOW)                 │
  │               │                                             │
  │               ▼                                             │
  │       Claude LLM Generation (with citation prompting)       │
  │               │                                             │
  │               ▼                                             │
  │       ┌───────────────────────────┐                         │
  │       │ Post-processing           │                         │
  │       │  • Citation parsing       │                         │
  │       │  • NLI faithfulness check │                         │
  │       │  • Staleness detection    │                         │
  │       └───────────────────────────┘                         │
  │               │                                             │
  │               ▼                                             │
  │       Answer + Citations + Confidence + Flagged Claims      │
  │                                                             │
  └─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Docker (recommended)

```bash
# 1. Clone and configure
git clone <repo-url> && cd ohara
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

# 2. Launch
docker-compose up --build

# 3. Ingest sample docs
curl -X POST http://localhost:8000/api/ingest/directory \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/app/sample_docs"}'

# 4. Search
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "How does JWT authentication work?"}'
```

Frontend is at **http://localhost:3000**, API at **http://localhost:8000**.

### Local Development

```bash
# Backend
pip install -r requirement.txt
uvicorn src.api.app:app --reload --port 8000

# Frontend
cd src/frontend && npm install && npm run dev

# Tests
pytest tests/ -v

# Benchmarks
python3 -m src.evaluation.benchmark
```

## Features

### 5 Chunking Strategies
| Strategy | Best For | How It Works |
|----------|----------|-------------|
| Fixed-size | General text | Sliding window with token overlap |
| Recursive | Long prose | Splits on paragraphs → sentences → words |
| Header-based | Markdown/docs | Splits on `#` headers, preserves section hierarchy |
| Parent-child | Dense documents | Two-level: retrieve child, return parent for context |
| Code-aware | Source code | Uses tree-sitter AST to split on function/class boundaries |

### Hybrid Retrieval
- **BM25** for exact keyword matching (term frequency)
- **Dense vectors** for semantic similarity (all-MiniLM-L6-v2)
- **Reciprocal Rank Fusion** combines both (k=60)
- **Cross-encoder reranking** for final precision (ms-marco-MiniLM-L-6-v2)

### Hallucination Prevention
- **Source attribution**: every claim must cite a `[SOURCE: chunk_id]` marker
- **NLI faithfulness scoring**: nli-deberta-v3-base checks each sentence against source chunks
- **Confidence indicators**: HIGH / MEDIUM / LOW based on retrieval quality + diversity + faithfulness
- **Flagged claims**: unsupported sentences are explicitly surfaced to the user
- **Staleness detection**: warns when source documents are outdated

### Evaluation Pipeline
- RAGAS-style metrics: Recall@5, MRR, Context Precision, Answer Relevancy, Faithfulness
- 50-question evaluation dataset (factual, conceptual, keyword, cross-document, no-answer)
- Benchmark runner comparing all 4 retrieval methods

## API Reference

### `POST /api/ingest`
Ingest a single file.
```json
// Request
{ "source_path": "/path/to/doc.md" }

// Response
{ "doc_id": "doc.md", "chunks_created": 8, "strategy_used": "header_based" }
```

### `POST /api/ingest/directory`
Ingest all supported files in a directory.
```json
// Request
{ "directory_path": "/path/to/docs/" }

// Response
{
  "docs_processed": 3,
  "total_chunks": 24,
  "per_doc_stats": [
    { "filename": "auth.md", "chunk_count": 12, "strategy": "header_based" }
  ]
}
```

### `POST /api/search`
Full RAG search with LLM generation and citations.
```json
// Request
{ "query": "How does JWT refresh work?", "top_k": 5 }

// Response
{
  "answer": "JWT refresh tokens have a 7-day expiry and use rotation...",
  "citations": [
    {
      "claim_text": "Refresh tokens have a 7-day expiry",
      "chunk_id": "auth_arch_chunk_3",
      "source_path": "auth_architecture.md",
      "section_hierarchy": ["Authentication", "Refresh Tokens"]
    }
  ],
  "confidence": { "level": "HIGH", "score": 0.85 },
  "faithfulness": { "score": 0.92, "flagged_claims": [] },
  "raw_chunks": [...],
  "timing": { "retrieval_ms": 45, "generation_ms": 1200 }
}
```

### `POST /api/search/compare`
Compare all 4 retrieval methods side by side (no LLM generation).
```json
// Request
{ "query": "kubectl rollout", "top_k": 5 }

// Response
{
  "bm25": [{ "chunk_id": "...", "score": 0.82, ... }],
  "vector": [...],
  "hybrid": [...],
  "reranked": [...]
}
```

### `GET /api/health`
```json
// Response
{ "status": "healthy", "docs_count": 24, "chunks_count": 24, "index_ready": true }
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend framework | FastAPI + Uvicorn |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2, 384-dim) |
| Vector store | ChromaDB (cosine similarity, persistent) |
| Keyword search | BM25Okapi (rank-bm25) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Faithfulness | cross-encoder/nli-deberta-v3-base (NLI) |
| LLM | Claude API (anthropic SDK) |
| PDF extraction | PyMuPDF |
| Code parsing | tree-sitter (Python, JavaScript) |
| Logging | loguru (text or structured JSON) |
| Frontend | Next.js + React + Tailwind CSS |
| Containerization | Docker + docker-compose |

## Design Decisions

### Why 5 chunking strategies?

Each document type has different structure. Fixed-size chunks destroy markdown headers. Header-based chunking fails on plain text. Code-aware chunking uses tree-sitter ASTs to respect function/class boundaries — splitting mid-function produces useless fragments. The selector auto-picks the right strategy based on source type, so users don't have to think about it.

### Why hybrid retrieval (BM25 + vector)?

BM25 excels at exact keyword matches ("kubectl rollout undo") but misses semantic paraphrases. Dense vectors catch semantic similarity ("how to revert a deployment") but can miss specific terms. Reciprocal Rank Fusion combines both ranked lists without needing score normalization — a document ranked highly by either method surfaces to the top.

### Why cross-encoder reranking?

Bi-encoder retrieval (embedding cosine similarity) is fast but approximate — it compresses each text independently into a fixed vector. Cross-encoders process the query-document pair jointly, capturing token-level interactions. In testing, reranking changed the top result in 40% of queries, correcting cases where the bi-encoder ranked a tangentially related chunk above the best match.

### Why NLI faithfulness scoring?

Prompt engineering alone cannot prevent hallucination — even with "only use provided sources" instructions, LLMs interpolate and fabricate. NLI (Natural Language Inference) provides a structural check: each sentence in the answer is tested against every source chunk for entailment. Claims with entailment probability below 0.5 are flagged. This catches fabricated details that citation-only approaches miss, because a citation can exist even when the claim doesn't match the cited source.

## Project Structure

```
src/
├── models.py              # Pydantic models (Document, Chunk, RetrievalResult, etc.)
├── config.py              # All config with env var overrides
├── logging_config.py      # loguru setup (text / JSON mode)
├── query_pipeline.py      # End-to-end query orchestration
├── ingestion/
│   ├── extractors/        # markdown, text, pdf, web extractors + factory
│   ├── chunkers/          # 5 strategies + auto-selector
│   └── pipeline.py        # Ingest orchestration with dedup + truncation
├── storage/
│   ├── embedder.py        # sentence-transformers singleton
│   ├── vector_store.py    # ChromaDB wrapper
│   └── bm25_store.py      # BM25Okapi index
├── retrieval/
│   ├── bm25_retriever.py  # BM25 retriever
│   ├── vector_retriever.py # Dense vector retriever
│   ├── hybrid.py          # Reciprocal Rank Fusion
│   ├── reranker.py        # Cross-encoder reranker
│   └── pipeline.py        # Retrieval orchestration (4 methods)
├── generation/
│   ├── generator.py       # Claude API with retry logic
│   ├── citation_parser.py # [SOURCE: id] extraction
│   ├── faithfulness.py    # NLI entailment scoring
│   ├── confidence.py      # Composite confidence scoring
│   └── staleness.py       # Source freshness detection
├── evaluation/
│   ├── dataset.py         # 50-question eval dataset loader
│   ├── metrics.py         # RAGAS-style metrics
│   └── benchmark.py       # Benchmark runner
├── api/
│   ├── app.py             # FastAPI app with CORS + exception handlers
│   └── routes.py          # API endpoints
└── frontend/              # Next.js + React + Tailwind UI
```

## Screenshots

> _Add screenshots of the search UI, compare view, and answer panel here._

## License

MIT
