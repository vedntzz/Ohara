# Ohara: LLM & RAG Experimentation, Evaluation, and Optimization Platform
## Master Project Context & Agent Memory (`PROJECT_CONTEXT.md`)

> **Note for AI Agents:** This document is the single source of truth for the project vision, 10-phase technical roadmap, architectural standards, and current implementation progress. Always inspect and update this file as milestones are completed, and ensure `README.md` is kept in sync with actual implemented capabilities.

---

## 1. Project Vision & Identity

**Ohara** is a modular, reproducible **LLM & RAG Experimentation, Evaluation, and Optimization Platform**. 

Instead of being a toy demo or conversational chatbot wrapper, Ohara serves as developer and ML infrastructure that benchmarks, evaluates, and optimizes the entire LLM retrieval, fine-tuning, and inference lifecycle across:
- **Retrieval Quality**: Recall@K, Precision@K, MRR, nDCG@K, Context Precision.
- **Answer Quality**: NLI Faithfulness, Answer Relevancy, Citation Precision.
- **System Performance**: Latency (p50/p95/p99), Tokens/Sec, VRAM footprint, and API Inference Cost ($).
- **Automated Quality Gates**: CI/CD RAG regression testing to block quality degradation in production.

---

## 2. Mandatory Coding Constraints

All code written across this repository MUST strictly follow these rules:
- **Function Length**: Maximum 20 lines per function.
- **Comments & Docstrings**: At most 1 line per comment/docstring.
- **File Length**: Maximum ~400 lines per file (modular design).
- **Folder Structure**: Clean, modular, and strongly typed folder hierarchy.

---

## 3. Master 10-Phase Roadmap & Status Tracker

| Phase | Description | Key Modules & Technologies | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Core Experimentation Engine** | `ExperimentConfig`, Pipeline Runner, 5 Chunkers (Fixed, Recursive, Header, Parent-Child, Semantic), BM25/Dense/Hybrid Retrieval, Cross-Encoder Reranker, Multi-Provider LLMs (DeepSeek/Kimi/Claude/OpenAI). | ✅ Completed (196/196 tests passing) |
| **Phase 2** | **Evaluation & Benchmark Suite** | Categorized Benchmark Dataset (factual, multi-hop, unanswerable, keyword, semantic), Metrics Engine (Recall@K, Precision@K, MRR, nDCG@K, Context Precision, Faithfulness, Relevancy, Citation Precision), Artifact Generator. | ✅ Completed (206/206 tests passing) |
| **Phase 3** | **Local Experiment Tracker & CI Gates** | MLflow-style local run tracker (`experiments/runs/<id>`), Automated Multi-Config Comparison Matrix (`comparator.py`), GitHub Actions CI/CD Regression Gate CLI (`gates.py`). | ✅ Completed (216/216 tests passing) |
| **Phase 4** | **LLM Optimization & Fine-Tuning** | HuggingFace Transformers, PEFT (LoRA), TRL, bitsandbytes (QLoRA), 4-bit quantization, Base vs LoRA vs QLoRA benchmark comparison. | 🟡 In Progress |
| **Phase 5** | **Advanced Inference & Cost Profiler** | AWQ / GPTQ / bitsandbytes quantization profiling, KV-cache measurement, batching, speculative decoding instrumentation, Quality vs Cost frontier. | ⚪ Pending |
| **Phase 6** | **Late Chunking & Advanced Retrieval** | Contextual token embeddings (Late Chunking), Query Expansion, HyDE (Hypothetical Document Embeddings), Multi-query generation, Metadata filtering. | ⚪ Pending |
| **Phase 7** | **Agentic & Corrective RAG** | Controlled agent with Planner $\rightarrow$ Retriever $\rightarrow$ Evaluator loop, Multi-step iterative retrieval, Self-correction, Normal vs Agentic RAG benchmarks. | ⚪ Pending |
| **Phase 8** | **Observability & Distributed Tracing** | OpenTelemetry tracing across pipeline stages, Step-by-step latency breakdown, Token accounting, GPU memory profiler. | ⚪ Pending |
| **Phase 9** | **Production CI Regression System** | PR-triggered automated regression suite, Configurable quality gate thresholds (`gates.yaml`), Automated diff reports. | ⚪ Pending |
| **Phase 10** | **Experiment Studio UI** | Next.js 16 Workbench: Run Experiments, Compare Matrix, Visual Radar/Bar Charts, Trace Inspector, Dataset & Model Manager. | ⚪ Pending |

---

## 4. Codebase Directory Structure

```
ohara/
├── data/                         # Local storage (ChromaDB, BM25 indices)
├── eval_data/                    # Benchmark QA datasets & golden references
│   ├── qa_pairs.json             # Core test questions
│   └── categorized_benchmark.json# 50-item 5-category benchmark dataset
├── experiments/                  # Experiment tracking outputs
│   ├── configs/                  # Declarative experiment configuration YAMLs
│   └── runs/                     # Run artifacts, configs, and metric logs
├── sample_docs/                  # Multi-service architecture docs (Auth, Deploy, DB, Gateway)
├── scripts/                      # Verification and model download scripts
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
│   │   ├── runner.py             # Document -> Chunk -> Embed -> Retrieve -> Rerank -> Generate
│   │   └── tracker.py            # Local MLflow-style run tracker & artifact store
│   ├── generation/               # Multi-provider LLM generation & faithfulness
│   ├── ingestion/                # Document loading & 5 chunking strategies (including Semantic)
│   ├── models.py                 # Core Pydantic data schemas
│   ├── query_pipeline.py         # End-to-end query orchestrator
│   ├── retrieval/                # Search & ranking algorithms (BM25, Vector, RRF, Cross-Encoder)
│   └── storage/                  # Storage layers for vector & inverted index
├── tests/                        # Comprehensive pytest suite (216 tests passing)
└── requirement.txt               # Python package dependencies
```
