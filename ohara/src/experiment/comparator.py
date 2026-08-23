# Experiment comparison engine producing multi-run metric tables and winner rankings.
import sys
from typing import Any, Dict, List, Optional
from src.experiment.tracker import ExperimentRun, ExperimentTracker

# Extract summary row for an experiment run.
def _extract_run_row(run: ExperimentRun) -> Dict[str, Any]:
    c, m, meta = run.config, run.metrics, run.metadata
    return {
        "id": meta.experiment_id,
        "strategy": f"{c.chunker.strategy}+{c.retriever.method}" + ("+rerank" if c.reranker.enabled else ""),
        "recall_at_5": m.get("recall_at_5", 0.0),
        "precision_at_5": m.get("precision_at_5", 0.0),
        "mrr": m.get("mrr", 0.0),
        "ndcg_at_5": m.get("ndcg_at_5", 0.0),
        "faithfulness": m.get("faithfulness", 0.0),
        "latency_p95_ms": meta.latency_p95_ms,
        "cost_usd": meta.estimated_cost_usd,
    }

# Compute weighted composite score to rank experiment configurations.
def compute_composite_score(row: Dict[str, Any]) -> float:
    r = row.get("recall_at_5", 0.0)
    f = row.get("faithfulness", 0.0)
    n = row.get("ndcg_at_5", 0.0)
    lat = max(1.0, row.get("latency_p95_ms", 100.0))
    lat_penalty = min(1.0, 500.0 / lat)
    return round(0.35 * r + 0.35 * f + 0.20 * n + 0.10 * lat_penalty, 4)

# Compare multiple experiment runs and return markdown summary table.
def compare_runs(runs: List[ExperimentRun]) -> str:
    if not runs:
        return "No runs to compare."
    rows = [_extract_run_row(r) for r in runs]
    for r in rows:
        r["score"] = compute_composite_score(r)
    rows.sort(key=lambda x: x["score"], reverse=True)
    return _format_comparison_table(rows)

# Format structured rows into clean Markdown table.
def _format_comparison_table(rows: List[Dict[str, Any]]) -> str:
    header = [
        "| Rank | Experiment ID | Strategy | Recall@5 | Precision@5 | MRR | nDCG@5 | Faithfulness | Latency p95 | Score |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for i, r in enumerate(rows):
        badge = " 🏆" if i == 0 else ""
        header.append(f"| {i+1} | {r['id']}{badge} | {r['strategy']} | {r['recall_at_5']:.3f} | {r['precision_at_5']:.3f} | {r['mrr']:.3f} | {r['ndcg_at_5']:.3f} | {r['faithfulness']:.3f} | {r['latency_p95_ms']:.1f}ms | **{r['score']:.4f}** |")
    return "\n".join(header)

# CLI main entrypoint for comparing experiment run IDs.
def main(run_ids: Optional[List[str]] = None) -> None:
    ids = run_ids or sys.argv[1:]
    tracker = ExperimentTracker()
    runs = [tracker.get_run(rid) for rid in ids if tracker.get_run(rid) is not None]
    if not runs:
        print("No valid experiment runs found.")
        return
    print("\n" + compare_runs(runs) + "\n")

if __name__ == "__main__":
    main()
