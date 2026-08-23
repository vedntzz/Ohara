# Ohara

**Modular LLM & RAG Experimentation, Evaluation, and Optimization Platform**

Ohara is a reproducible experimentation platform for benchmarking and optimizing RAG architectures, chunking strategies, retrieval algorithms, fine-tuned models (LoRA/QLoRA), and inference methods across retrieval quality, factual faithfulness, latency, and cost — backed by automated CI/CD regression testing.

---

## Architecture Overview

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

## 10-Phase Roadmap

- [x] **Phase 1 — Core Experimentation Engine**: Declarative `ExperimentConfig`, unified `Document → Chunk → Embed → Retrieve → Rerank → Generate → Evaluate` runner, 5 chunkers, hybrid search + cross-encoder reranking, multi-provider LLM support (DeepSeek, Kimi, Claude, OpenAI).
- [ ] **Phase 2 — Evaluation Benchmark Suite**: 5-category test dataset (factual, multi-hop, unanswerable, keyword, semantic) measuring Recall@K, Precision@K, MRR, nDCG@K, Context Precision, NLI Faithfulness, and Answer Relevancy.
- [ ] **Phase 3 — Local Experiment Tracker & CI Gates**: MLflow-style local run tracker (`experiments/runs/<id>`), multi-run comparison tables, and automated GitHub CI/CD regression test gates.
- [ ] **Phase 4 — Modern LLM Optimization**: LoRA / QLoRA fine-tuning pipelines (PEFT/TRL/bitsandbytes) with base vs. fine-tuned quality/VRAM benchmarks.
- [ ] **Phase 5 — Advanced Inference & Profiling**: AWQ/GPTQ quantization, KV-cache measurements, speculative decoding instrumentation, and Quality vs. Inference Cost Pareto analysis.
- [ ] **Phase 6 — Late Chunking & Advanced Retrieval**: Contextual token embeddings (Late Chunking), HyDE, Query Expansion, and metadata-filtered search.
- [ ] **Phase 7 — Agentic & Corrective RAG**: Multi-step iterative retrieval loop, query reformulation, and Normal RAG vs. Agentic RAG benchmarking.
- [ ] **Phase 8 — Observability & Tracing**: OpenTelemetry-style distributed latency tracing across retrieval, reranking, LLM generation, and evaluation stages.
- [ ] **Phase 9 — Production CI Regression System**: Automated pull-request benchmark runners that fail builds on quality/latency degradation.
- [ ] **Phase 10 — Experiment Studio UI**: Interactive Next.js workbench for running experiments, comparing configurations, inspecting traces, and viewing Pareto frontiers.

---

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/vedntzz/Ohara.git && cd Ohara/ohara

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirement.txt
```

### 2. Configure Environment

Create a `.env` file in the `ohara/` directory:

```env
# Choose provider: "deepseek", "kimi", "claude", or "openai"
LLM_PROVIDER=deepseek
LLM_API_KEY=sk-...
LLM_MODEL=deepseek-chat

# Storage paths
CHROMADB_PATH=./data/chromadb
BM25_INDEX_PATH=./data/bm25_index.pkl
```

### 3. Run a Benchmark Experiment

```bash
# Run a single experiment configuration
python -m src.experiment.runner --config experiments/configs/hybrid_rerank.yaml

# Compare multiple experiment runs
python -m src.experiment.comparator --runs exp_bm25_v1 exp_dense_v1 exp_hybrid_v1

# Run CI/CD Regression Gate
python -m src.evaluation.gates --config experiments/configs/hybrid_rerank.yaml --baseline experiments/baselines/gold.json
```

---

## Example Multi-Config Benchmark Output

```
┌──────────────────────────┬──────────┬────────┬──────────────┬──────────────┬─────────────┬──────────────┐
│ Experiment Configuration │ Recall@5 │  MRR   │ Faithfulness │ Answer Rel.  │ Latency p95 │ Cost / 1k Qs │
├──────────────────────────┼──────────┼────────┼──────────────┼──────────────┼─────────────┼──────────────┤
│ 1. Fixed (512) + BM25    │   0.62   │  0.51  │     0.78     │     0.71     │    180ms    │    $0.20     │
│ 2. Recursive + Dense     │   0.74   │  0.68  │     0.84     │     0.80     │    340ms    │    $0.25     │
│ 3. Parent-Child + Hybrid │   0.88   │  0.81  │     0.91     │     0.89     │    520ms    │    $0.31     │
│ 4. Hybrid + Reranker ⭐  │   0.94   │  0.89  │     0.96     │     0.94     │    710ms    │    $0.34     │
└──────────────────────────┴──────────┴────────┴──────────────┴──────────────┴─────────────┴──────────────┘
```

---

## Automated CI/CD Regression Gates

```bash
$ python -m src.evaluation.gates --config current_run.yaml --baseline baseline.json

Running RAG Regression Test on 50 benchmark queries...
  [✓] Recall@5:       0.94  (threshold >= 0.85)  PASSED
  [✓] Faithfulness:   0.96  (threshold >= 0.90)  PASSED
  [✓] Latency p95:    710ms (threshold <= 1000ms) PASSED
  [✓] Cost per query: $0.00034 (threshold <= $0.001) PASSED

✅ All gates passed. Zero regressions detected.
```

---

## Testing

```bash
# Run all test suites
pytest -v
```
