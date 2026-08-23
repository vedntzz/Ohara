# Benchmark runner evaluating retrieval and generation across question categories.
import json
import os
import time
from typing import Any, Dict, List
from loguru import logger
from src.evaluation.dataset import EvalDataset
from src.evaluation.metrics import (
    answer_relevancy, citation_precision, context_precision,
    faithfulness_score, mrr, ndcg_at_k, precision_at_k, recall_at_k,
)
from src.models import RetrievalResult
from src.query_pipeline import QueryPipeline
from src.retrieval.pipeline import RetrievalPipeline

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sample_docs")
METHODS = ["bm25", "vector", "hybrid", "full"]

# Extract unique source file names from retrieved chunks.
def extract_source_paths(results: List[RetrievalResult]) -> List[str]:
    paths, seen = [], set()
    for r in results:
        name = os.path.basename(r.chunk.metadata.source_path)
        if name not in seen:
            paths.append(name)
            seen.add(name)
    return paths

# Compute IR metrics (recall, precision, MRR, nDCG, context precision) for a single query.
def score_retrieval(results: List[RetrievalResult], relevant_ids: List[str]) -> Dict[str, float]:
    sp = extract_source_paths(results)
    return {
        "recall_at_5": round(recall_at_k(sp, relevant_ids, k=5), 4),
        "precision_at_5": round(precision_at_k(sp, relevant_ids, k=5), 4),
        "mrr": round(mrr(sp, relevant_ids), 4),
        "ndcg_at_5": round(ndcg_at_k(sp, relevant_ids, k=5), 4),
        "context_precision": round(context_precision(sp, relevant_ids), 4),
    }

# Run retrieval evaluation across all methods on the dataset.
def run_retrieval_benchmarks(pipeline: RetrievalPipeline, dataset: EvalDataset) -> Dict[str, List[Dict[str, Any]]]:
    all_results: Dict[str, List[Dict[str, Any]]] = {}
    for method in METHODS:
        method_results = []
        for pair in dataset:
            t0 = time.time()
            out = pipeline.retrieve(pair.question, method=method)
            elapsed = (time.time() - t0) * 1000
            scores = score_retrieval(out["results"], pair.relevant_doc_ids)
            method_results.append({"id": pair.id, "category": pair.category, "timing_ms": round(elapsed, 1), **scores})
        all_results[method] = method_results
    return all_results

# Run generation evaluation for all dataset queries.
def run_generation_benchmarks(query_pipeline: QueryPipeline, dataset: EvalDataset) -> List[Dict[str, Any]]:
    gen_results = []
    for pair in dataset:
        t0 = time.time()
        resp = query_pipeline.query(pair.question)
        elapsed = (time.time() - t0) * 1000
        if resp.answer is None:
            gen_results.append(_make_empty_gen_result(pair, elapsed))
            continue
        relevancy = answer_relevancy(resp.answer.answer_text, pair.question)
        cit_prec = citation_precision(resp.answer.citations, resp.raw_chunks)
        gen_results.append({
            "id": pair.id, "category": pair.category, "timing_ms": round(elapsed, 1),
            "answer_relevancy": round(relevancy, 4), "faithfulness": round(resp.answer.faithfulness_score, 4),
            "citation_precision": round(cit_prec, 4), "confidence": resp.answer.confidence,
        })
    return gen_results

# Helper building empty generation result on failure or refusal.
def _make_empty_gen_result(pair: Any, elapsed: float) -> Dict[str, Any]:
    return {
        "id": pair.id, "category": pair.category, "timing_ms": round(elapsed, 1),
        "answer_relevancy": 0.0, "faithfulness": 0.0, "citation_precision": 0.0, "confidence": "LOW",
    }

# Compute arithmetic mean of metric keys across result dictionaries.
def aggregate_metrics(results: List[Dict[str, Any]], keys: List[str]) -> Dict[str, float]:
    if not results:
        return {k: 0.0 for k in keys}
    agg = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        agg[k] = round(sum(vals) / len(vals), 4) if vals else 0.0
    return agg

# Group and aggregate metrics by question category.
def aggregate_by_category(results: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    cats: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        cats.setdefault(r.get("category", "default"), []).append(r)
    return {cat: aggregate_metrics(cat_res, keys) for cat, cat_res in cats.items()}

# Format evaluation comparison into clean Markdown table.
def format_summary_table(retrieval_aggs: Dict[str, Dict[str, float]], gen_agg: Dict[str, float]) -> str:
    lines = [
        "| Retrieval Method | Recall@5 | Precision@5 | MRR | nDCG@5 | Latency p95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for method, metrics in retrieval_aggs.items():
        lines.append(f"| {method.upper()} | {metrics.get('recall_at_5', 0):.3f} | {metrics.get('precision_at_5', 0):.3f} | {metrics.get('mrr', 0):.3f} | {metrics.get('ndcg_at_5', 0):.3f} | {metrics.get('timing_ms', 0):.1f}ms |")
    lines.extend([
        "",
        "### Generation Quality",
        f"- **Faithfulness:** {gen_agg.get('faithfulness', 0):.3f}",
        f"- **Answer Relevancy:** {gen_agg.get('answer_relevancy', 0):.3f}",
        f"- **Citation Precision:** {gen_agg.get('citation_precision', 0):.3f}",
    ])
    return "\n".join(lines)
