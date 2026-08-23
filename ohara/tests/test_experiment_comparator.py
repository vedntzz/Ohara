# Unit tests for ExperimentComparator multi-run evaluation.
import pytest
from src.experiment.comparator import _extract_run_row, compare_runs, compute_composite_score
from src.experiment.config import ChunkerConfig, ExperimentConfig, RerankerConfig, RetrieverConfig
from src.experiment.tracker import ExperimentRun, RunMetadata

# Helper building a mock experiment run.
def _make_run(exp_id: str, strategy: str, recall: float, faith: float, latency: float) -> ExperimentRun:
    cfg = ExperimentConfig(
        experiment_id=exp_id,
        chunker=ChunkerConfig(strategy=strategy),
        retriever=RetrieverConfig(method="hybrid"),
        reranker=RerankerConfig(enabled=True),
    )
    meta = RunMetadata(experiment_id=exp_id, latency_p95_ms=latency)
    return ExperimentRun(metadata=meta, config=cfg, metrics={"recall_at_5": recall, "faithfulness": faith, "ndcg_at_5": recall * 0.95})

class TestExperimentComparator:
    # Test extract run row helper.
    def test_extract_run_row(self):
        run = _make_run("exp_1", "semantic", 0.95, 0.90, 450.0)
        row = _extract_run_row(run)
        assert row["id"] == "exp_1"
        assert row["recall_at_5"] == 0.95
        assert row["faithfulness"] == 0.90
        assert row["latency_p95_ms"] == 450.0

    # Test composite score calculation.
    def test_composite_score(self):
        row_high = {"recall_at_5": 0.95, "faithfulness": 0.95, "ndcg_at_5": 0.90, "latency_p95_ms": 300.0}
        row_low = {"recall_at_5": 0.50, "faithfulness": 0.50, "ndcg_at_5": 0.45, "latency_p95_ms": 1200.0}
        assert compute_composite_score(row_high) > compute_composite_score(row_low)

    # Test multi-run markdown comparison table generation.
    def test_compare_runs_table(self):
        r1 = _make_run("exp_bm25", "fixed", 0.65, 0.75, 200.0)
        r2 = _make_run("exp_rerank", "semantic", 0.95, 0.92, 600.0)
        table = compare_runs([r1, r2])
        assert "exp_rerank" in table
        assert "exp_bm25" in table
        assert "Recall@5" in table
        assert "🏆" in table
