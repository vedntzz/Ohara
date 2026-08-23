# Ohara

**Modular LLM & RAG Experimentation, Evaluation, and Optimization Platform**

Ohara is a reproducible experimentation platform for benchmarking and optimizing RAG architectures, chunking strategies, retrieval algorithms, fine-tuned models (LoRA/QLoRA), and inference methods across retrieval quality, factual faithfulness, latency, and cost — backed by automated CI/CD regression testing.

---

## 10-Phase Roadmap & Architecture

```
                                      OHARA ARCHITECTURE
                                              │
                                    Experiment Engine
                                              │
                      ┌───────────────────────┼───────────────────────┐
                      ↓                       ↓                       ↓
             Retrieval Pipeline          Fine-Tuning              Inference
                      │                       │                       │
           • Chunking (5 Strategies)     • LoRA (PEFT)           • Quantization
           • BM25 + Dense Vector         • QLoRA (4-bit)         • KV-Cache Profiling
           • Hybrid RRF Fusion           • Domain Adaptation     • Speculative Decoding
           • Cross-Encoder Reranker      • Base vs LoRA Bench    • Batching & VRAM
                      │                       │                       │
                      └───────────────────────┼───────────────────────┘
                                              ↓
                                      Evaluation Suite
                     (Recall@K, MRR, nDCG, Context Precision, Faithfulness)
                                              ↓
                                   Experiment Tracker Store
                             (Configs, Metrics, Latency, Cost)
                                              ↓
                                     CI Regression Gates
                                (GitHub Actions / PR Blocker)
                                              ↓
                                   Experiment Studio UI
```

---

## Repository Structure

- [`PROJECT_CONTEXT.md`](file:///Users/vedant/Documents/Ohera/Ohara/PROJECT_CONTEXT.md): Master architectural memory & 10-phase roadmap status.
- [`ohara/`](file:///Users/vedant/Documents/Ohera/Ohara/ohara): Main codebase containing the backend experiment engine, evaluation suite, test suite, and Next.js UI.
  - [`ohara/src/experiment/`](file:///Users/vedant/Documents/Ohera/Ohara/ohara/src/experiment): Declarative `ExperimentConfig`, multi-run comparison, and local tracker.
  - [`ohara/src/evaluation/`](file:///Users/vedant/Documents/Ohera/Ohara/ohara/src/evaluation): Benchmark datasets, IR metrics (Recall@K, MRR, nDCG), NLI Faithfulness, and CI regression gates.
  - [`ohara/src/ingestion/`](file:///Users/vedant/Documents/Ohera/Ohara/ohara/src/ingestion): 5 chunkers and extractors.
  - [`ohara/src/retrieval/`](file:///Users/vedant/Documents/Ohera/Ohara/ohara/src/retrieval): BM25, dense vector, RRF fusion, cross-encoder reranking.
  - [`ohara/src/generation/`](file:///Users/vedant/Documents/Ohera/Ohara/ohara/src/generation): Multi-provider LLM (DeepSeek, Kimi, Claude, OpenAI), citation parsing, NLI claim verification.

---

## Getting Started

See [`ohara/README.md`](file:///Users/vedant/Documents/Ohera/Ohara/ohara/README.md) for complete installation, environment setup, and benchmark execution instructions.
