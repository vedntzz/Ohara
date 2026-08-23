# CLAUDE.md — Agent Guidelines & Project Memory for Ohara

## 1. Project Vision & Identity

**Ohara** is a modular, reproducible **LLM & RAG Experimentation, Evaluation, and Optimization Platform**.

Ohara is **NOT** a simple chatbot or Perplexity wrapper. It is developer and ML infrastructure designed to systematically benchmark, optimize, and gate the entire LLM retrieval, fine-tuning, and inference lifecycle across:
- **Retrieval Quality:** Recall@K, Precision@K, MRR, nDCG@K, Context Precision.
- **Answer Quality:** NLI Entailment Faithfulness, Answer Relevancy, Citation Precision.
- **System Performance:** Latency (p50/p95/p99), Tokens/Sec, VRAM footprint, and Inference Cost ($/query).
- **CI/CD Quality Gates:** Automated RAG regression testing to prevent quality degradation in production.

---

## 2. Mandatory Coding Constraints

Any code generated for this repository MUST strictly follow these rules:
1. **Function Length:** Maximum 20 lines per function.
2. **Comments & Docstrings:** Maximum 1 line per comment/docstring (`# Comment` or `"""Docstring."""`).
3. **File Length:** Maximum ~400 lines per file (modular design).
4. **Folder Structure:** Clean, strongly typed package hierarchy under `src/`.
5. **Environment:** Use the native virtual environment at `ohara/.venv`.

---

## 3. What Has Been Completed (Milestone 1 — 100% Tested)

All 216 tests passing (`.venv/bin/pytest -v`):

### Phase 1: Core Experimentation Engine
- **Declarative Config (`src/experiment/config.py`):** `ExperimentConfig`, `ChunkerConfig`, `EmbeddingConfig`, `RetrieverConfig`, `RerankerConfig`, `GeneratorConfig` with YAML/JSON parsing.
- **Semantic Chunker (`src/ingestion/chunkers/semantic.py`):** Embedding distance-based semantic splitting with cosine similarity thresholding.
- **Chunker Factory (`src/ingestion/chunkers/selector.py`):** Unified selector for Fixed, Recursive, Header, Parent-Child, Code-Aware, and Semantic strategies.
- **Multi-Provider LLM (`src/generation/generator.py`):** Universal client supporting DeepSeek (V3/R1), Kimi (Moonshot AI), Claude, and OpenAI.
- **Pipeline Runner (`src/experiment/runner.py`):** Modular orchestrator executing `Document → Chunk → Embed → Retrieve → Rerank → Generate`.

### Phase 2: Evaluation & Benchmark Suite
- **5-Category Benchmark Dataset (`eval_data/categorized_benchmark.json`):** 50 golden QA pairs across `factual`, `multi_hop`, `unanswerable`, `keyword`, and `semantic` categories.
- **Metrics Engine (`src/evaluation/metrics.py`):** Recall@K, Precision@K, MRR, nDCG@K, Context Precision, NLI Faithfulness, Answer Relevancy, Citation Precision.
- **Benchmark Runner (`src/evaluation/benchmark.py`):** Category-level breakdowns, JSON reports, and formatted Markdown tables.

### Phase 3: Local Experiment Tracker & CI Gates
- **Local Tracker (`src/experiment/tracker.py`):** MLflow-style run logger saving `config.yaml`, `metadata.json` (git commit SHA, timestamp, latency, tokens, cost), `metrics.json`, and query artifacts to `experiments/runs/<exp_id>/`.
- **Multi-Run Comparator (`src/experiment/comparator.py`):** Side-by-side run matrix with composite scoring ($0.35 \times \text{Recall} + 0.35 \times \text{Faithfulness} + 0.20 \times \text{nDCG} + 0.10 \times \text{Latency}$) and winner badges (🏆).
- **CI Regression Gate CLI (`src/evaluation/gates.py`):** Threshold and baseline diff evaluator that exits `0` on PASS or `1` on FAIL for GitHub Actions.

---

## 4. What Needs to Be Done (Roadmap: Phases 4–10)

| Phase | Title | Scope & Deliverables |
| :--- | :--- | :--- |
| **Phase 4** | **LLM Optimization & Fine-Tuning** | HuggingFace Transformers, PEFT (LoRA), TRL, bitsandbytes (QLoRA), 4-bit quantization, Base vs LoRA vs QLoRA benchmark comparison. |
| **Phase 5** | **Advanced Inference & Cost Profiler** | AWQ / GPTQ / bitsandbytes quantization profiling, KV-cache measurement, batching, speculative decoding instrumentation, Quality vs Cost frontier. |
| **Phase 6** | **Late Chunking & Advanced Retrieval** | Contextual token embeddings (Late Chunking), Query Expansion, HyDE (Hypothetical Document Embeddings), Multi-query generation, Metadata filtering. |
| **Phase 7** | **Agentic & Corrective RAG** | Controlled agent with Planner $\rightarrow$ Retriever $\rightarrow$ Evaluator loop, Multi-step iterative retrieval, Self-correction, Normal vs Agentic RAG benchmarks. |
| **Phase 8** | **Observability & Distributed Tracing** | OpenTelemetry tracing across pipeline stages, Step-by-step latency breakdown, Token accounting, GPU memory profiler. |
| **Phase 9** | **Production CI Regression System** | PR-triggered automated regression suite, Configurable quality gate thresholds (`gates.yaml`), Automated diff reports. |
| **Phase 10** | **Experiment Studio UI** | Next.js 16 Workbench: Run Experiments, Compare Matrix, Visual Radar/Bar Charts, Trace Inspector, Dataset & Model Manager. |

---

## 5. Directory Map

```
ohara/
├── data/                         # Persistent stores (ChromaDB, BM25 indices)
├── eval_data/                    # Benchmark QA datasets & golden references
│   ├── qa_pairs.json             # Core test QA pairs
│   └── categorized_benchmark.json# 50-item 5-category benchmark dataset
├── experiments/                  # Experiment tracking outputs
│   ├── configs/                  # Declarative experiment configuration YAMLs
│   └── runs/                     # Run artifacts, configs, and metric logs
├── sample_docs/                  # Multi-service architecture docs (Auth, Deploy, DB, Gateway)
├── scripts/                      # Verification and helper scripts
├── src/
│   ├── api/                      # FastAPI REST API & routes
│   ├── config.py                 # Centralized configuration & environment variables
│   ├── evaluation/               # Metric calculations & evaluation runners
│   │   ├── benchmark.py          # Benchmark runner with category breakdowns & Markdown tables
│   │   ├── dataset.py            # Categorized EvalDataset loader
│   │   ├── gates.py              # CI/CD regression test gates CLI
│   │   └── metrics.py            # Recall@K, Precision@K, MRR, nDCG@K, Context/Citation Precision
│   ├── experiment/               # Experiment engine & tracking
│   │   ├── comparator.py         # Multi-experiment comparison & ranking table generator
│   │   ├── config.py             # Declarative ExperimentConfig schema
│   │   └── tracker.py            # Local MLflow-style run tracker & artifact store
│   ├── generation/               # Multi-provider LLM generation & faithfulness
│   ├── ingestion/                # Document loading & 5 chunking strategies (including Semantic)
│   ├── models.py                 # Core Pydantic data schemas
│   ├── query_pipeline.py         # End-to-end query orchestrator
│   ├── retrieval/                # Search & ranking algorithms (BM25, Vector, RRF, Cross-Encoder)
│   └── storage/                  # Storage layers for vector & inverted index
└── tests/                        # Comprehensive pytest suite (216 tests passing)
```

---

## 6. Developer Commands Cheat Sheet

All commands are run from the `ohara/` directory:

```bash
# Activate virtualenv
source .venv/bin/activate

# Run full test suite (216 tests)
.venv/bin/pytest -v

# Run categorized benchmark evaluation
.venv/bin/python -m src.evaluation.benchmark

# Compare experiment runs
.venv/bin/python -m src.experiment.comparator <exp_id_1> <exp_id_2>

# Check CI regression gates for a run
.venv/bin/python -m src.evaluation.gates --run <exp_id>

# Run FastAPI backend server
.venv/bin/uvicorn src.api.main:app --reload --port 8000
```
