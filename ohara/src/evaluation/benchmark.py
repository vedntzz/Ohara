"""
Benchmark runner for evaluating retrieval and generation quality.

Ingests sample docs, runs all 4 retrieval methods and full generation
pipeline against the evaluation dataset, computes RAGAS-style metrics,
and outputs results as console tables and JSON.
"""

import json
import os
import sys
import tempfile
import time
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.evaluation.dataset import EvalDataset
from src.evaluation.metrics import (
    answer_relevancy,
    context_precision,
    faithfulness_score,
    mrr,
    recall_at_k,
)
from src.ingestion.pipeline import ingest_directory
from src.models import RetrievalResult
from src.query_pipeline import QueryPipeline
from src.retrieval.pipeline import RetrievalPipeline
from src.storage.bm25_store import BM25Store
from src.storage.vector_store import VectorStore

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sample_docs")
RESULTS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "eval_data", "benchmark_results.json"
)
METHODS = ["bm25", "vector", "hybrid", "full"]
RET_KEYS = ["recall_at_5", "mrr", "context_precision"]
GEN_KEYS = ["answer_relevancy", "faithfulness"]


def extract_source_paths(results: List[RetrievalResult]) -> List[str]:
    """Extract unique source filenames from retrieval results."""
    paths, seen = [], set()
    for r in results:
        name = os.path.basename(r.chunk.metadata.source_path)
        if name not in seen:
            paths.append(name)
            seen.add(name)
    return paths


def score_retrieval(
    results: List[RetrievalResult], relevant_ids: List[str]
) -> Dict[str, float]:
    """Compute recall@5, MRR, and context precision for one question."""
    sp = extract_source_paths(results)
    return {
        "recall_at_5": recall_at_k(sp, relevant_ids, k=5),
        "mrr": mrr(sp, relevant_ids),
        "context_precision": context_precision(sp, relevant_ids),
    }


def run_retrieval_benchmarks(
    pipeline: RetrievalPipeline, dataset: EvalDataset
) -> Dict:
    """Run retrieval benchmarks for all methods and questions."""
    all_results: Dict = {}
    for method in METHODS:
        method_results = []
        for pair in dataset:
            t0 = time.time()
            out = pipeline.retrieve(pair.question, method=method)
            elapsed = (time.time() - t0) * 1000
            scores = score_retrieval(out["results"], pair.relevant_doc_ids)
            method_results.append({
                "id": pair.id, "question_type": pair.question_type,
                "timing_ms": round(elapsed, 1), **scores,
            })
        all_results[method] = method_results
    return all_results


def run_generation_benchmarks(
    query_pipeline: QueryPipeline, dataset: EvalDataset
) -> List[Dict]:
    """Run generation benchmarks for all questions."""
    gen_results = []
    for pair in dataset:
        t0 = time.time()
        response = query_pipeline.query(pair.question)
        elapsed = (time.time() - t0) * 1000
        if response.answer is None:
            gen_results.append({
                "id": pair.id, "question_type": pair.question_type,
                "answer_relevancy": 0.0, "faithfulness": 0.0,
                "confidence": "LOW", "timing_ms": round(elapsed, 1),
            })
            continue
        ar = answer_relevancy(response.answer.answer_text, pair.question)
        gen_results.append({
            "id": pair.id, "question_type": pair.question_type,
            "answer_relevancy": round(ar, 4),
            "faithfulness": round(response.answer.faithfulness_score, 4),
            "confidence": response.answer.confidence,
            "timing_ms": round(elapsed, 1),
        })
    return gen_results


def aggregate_metrics(results: List[Dict], keys: List[str]) -> Dict:
    """Compute mean of each metric across all results."""
    agg = {}
    for k in keys:
        vals = [r[k] for r in results]
        agg[k] = round(sum(vals) / len(vals), 4) if vals else 0.0
    return agg


def aggregate_by_type(results: List[Dict], keys: List[str]) -> Dict[str, Dict]:
    """Compute mean metrics grouped by question type."""
    by_type: Dict[str, List[Dict]] = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r)
    return {qt: aggregate_metrics(items, keys) for qt, items in by_type.items()}


def _avg_time(results: List[Dict]) -> float:
    """Compute average timing from result dicts."""
    times = [r["timing_ms"] for r in results]
    return sum(times) / len(times) if times else 0.0


def print_retrieval_table(retrieval_results: Dict) -> None:
    """Print a comparison table of retrieval metrics by method."""
    print(f"\n  {'Method':<10} {'Recall@5':>10} {'MRR':>10} {'Ctx Prec':>10} {'Avg ms':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for method in METHODS:
        a = aggregate_metrics(retrieval_results[method], RET_KEYS)
        t = _avg_time(retrieval_results[method])
        print(f"  {method:<10} {a['recall_at_5']:>10.4f} {a['mrr']:>10.4f} "
              f"{a['context_precision']:>10.4f} {t:>10.1f}")


def print_type_breakdown(retrieval_results: Dict) -> None:
    """Print per-question-type breakdown for each retrieval method."""
    for method in METHODS:
        bt = aggregate_by_type(retrieval_results[method], RET_KEYS)
        print(f"\n  {method} by question type:")
        print(f"  {'Type':<18} {'Recall@5':>10} {'MRR':>10} {'Ctx Prec':>10}")
        print(f"  {'-'*18} {'-'*10} {'-'*10} {'-'*10}")
        for qt, a in sorted(bt.items()):
            print(f"  {qt:<18} {a['recall_at_5']:>10.4f} "
                  f"{a['mrr']:>10.4f} {a['context_precision']:>10.4f}")


def print_generation_table(gen_results: List[Dict]) -> None:
    """Print generation metrics summary and per-type breakdown."""
    a = aggregate_metrics(gen_results, GEN_KEYS)
    t = _avg_time(gen_results)
    print(f"\n  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*20} {'-'*10}")
    print(f"  {'Answer Relevancy':<20} {a['answer_relevancy']:>10.4f}")
    print(f"  {'Faithfulness':<20} {a['faithfulness']:>10.4f}")
    print(f"  {'Avg Time (ms)':<20} {t:>10.1f}")
    bt = aggregate_by_type(gen_results, GEN_KEYS)
    print(f"\n  Generation by question type:")
    print(f"  {'Type':<18} {'Relevancy':>10} {'Faith':>10}")
    print(f"  {'-'*18} {'-'*10} {'-'*10}")
    for qt, m in sorted(bt.items()):
        print(f"  {qt:<18} {m['answer_relevancy']:>10.4f} {m['faithfulness']:>10.4f}")


def save_results(
    retrieval_results: Dict, gen_results: List[Dict], path: str
) -> None:
    """Save full benchmark results to JSON."""
    output = {
        "retrieval": {},
        "generation": {
            "per_question": gen_results,
            "aggregate": aggregate_metrics(gen_results, GEN_KEYS),
            "by_type": aggregate_by_type(gen_results, GEN_KEYS),
        },
    }
    for method in METHODS:
        output["retrieval"][method] = {
            "per_question": retrieval_results[method],
            "aggregate": aggregate_metrics(retrieval_results[method], RET_KEYS),
            "by_type": aggregate_by_type(retrieval_results[method], RET_KEYS),
        }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)


def main() -> None:
    """Run the full evaluation benchmark."""
    sep = "=" * 78
    print(sep)
    print("EVALUATION BENCHMARK")
    print(sep)

    with tempfile.TemporaryDirectory() as tmpdir:
        chroma_path = os.path.join(tmpdir, "chromadb")
        vector_store = VectorStore(path=chroma_path)
        bm25_store = BM25Store()

        # 1. Ingest
        print(f"\n[1] INGESTION\n{sep}")
        result = ingest_directory(SAMPLE_DIR, vector_store, bm25_store)
        print(f"  {result['docs_processed']} docs, "
              f"{result['total_chunks']} chunks, {result['time_seconds']}s")

        # 2. Load dataset
        dataset = EvalDataset()
        print(f"  {len(dataset)} evaluation pairs loaded")

        # 3. Retrieval benchmarks
        print(f"\n[2] RETRIEVAL BENCHMARKS (4 methods x 50 questions)\n{sep}")
        ret_results = run_retrieval_benchmarks(
            RetrievalPipeline(vector_store, bm25_store), dataset)
        print_retrieval_table(ret_results)
        print_type_breakdown(ret_results)

        # 4. Generation benchmarks
        print(f"\n[3] GENERATION BENCHMARKS (50 questions)\n{sep}")
        gen_results = run_generation_benchmarks(
            QueryPipeline(vector_store, bm25_store), dataset)
        print_generation_table(gen_results)

        # 5. Save results
        save_results(ret_results, gen_results, RESULTS_PATH)
        print(f"\n  Results saved to {RESULTS_PATH}")

    print(f"\n{sep}\nEvaluation benchmark complete.\n{sep}")


if __name__ == "__main__":
    main()
