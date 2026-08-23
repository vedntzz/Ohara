# CI/CD regression test gates evaluating quality, latency, and cost against thresholds or baselines.
import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel
from src.experiment.tracker import ExperimentRun, ExperimentTracker

class RegressionGate(BaseModel):
    metric_name: str
    operator: str  # ">=" | "<=" | ">" | "<"
    threshold: float

    # Check if a given metric value satisfies this gate constraint.
    def evaluate(self, value: float) -> bool:
        if self.operator == ">=":
            return value >= self.threshold
        if self.operator == "<=":
            return value <= self.threshold
        if self.operator == ">":
            return value > self.threshold
        if self.operator == "<":
            return value < self.threshold
        return False

# Return default production quality and latency regression gates.
def get_default_gates() -> List[RegressionGate]:
    return [
        RegressionGate(metric_name="recall_at_5", operator=">=", threshold=0.80),
        RegressionGate(metric_name="faithfulness", operator=">=", threshold=0.85),
        RegressionGate(metric_name="mrr", operator=">=", threshold=0.70),
        RegressionGate(metric_name="latency_p95_ms", operator="<=", threshold=2000.0),
    ]

# Evaluate metrics against a list of regression gates.
def check_gates(metrics: Dict[str, float], gates: List[RegressionGate]) -> Tuple[bool, List[Dict[str, Any]]]:
    all_passed = True
    reports: List[Dict[str, Any]] = []
    for g in gates:
        val = metrics.get(g.metric_name, 0.0)
        passed = g.evaluate(val)
        if not passed:
            all_passed = False
        reports.append({
            "metric": g.metric_name, "value": val,
            "operator": g.operator, "threshold": g.threshold, "passed": passed,
        })
    return all_passed, reports

# Evaluate a run against a gold baseline ensuring no metric degrades beyond max_drop_pct.
def check_against_baseline(current_metrics: Dict[str, float], baseline_metrics: Dict[str, float], max_drop_pct: float = 0.05) -> Tuple[bool, List[Dict[str, Any]]]:
    all_passed = True
    reports: List[Dict[str, Any]] = []
    for metric, base_val in baseline_metrics.items():
        if metric in ("latency_p95_ms", "estimated_cost_usd"):
            continue
        curr_val = current_metrics.get(metric, 0.0)
        min_allowed = base_val * (1.0 - max_drop_pct)
        passed = curr_val >= min_allowed
        if not passed:
            all_passed = False
        reports.append({"metric": metric, "baseline": base_val, "current": curr_val, "min_allowed": round(min_allowed, 4), "passed": passed})
    return all_passed, reports

# Format gate evaluation report into readable console string.
def format_gate_report(reports: List[Dict[str, Any]]) -> str:
    lines = ["\n=== RAG CI/CD REGRESSION GATE REPORT ==="]
    for r in reports:
        status = "PASSED" if r["passed"] else "FAILED"
        icon = "✓" if r["passed"] else "✗"
        if "threshold" in r:
            lines.append(f"  [{icon}] {r['metric']}: {r['value']} (required {r['operator']} {r['threshold']}) -> {status}")
        else:
            lines.append(f"  [{icon}] {r['metric']}: current {r['current']:.4f} vs base {r['baseline']:.4f} (min {r['min_allowed']:.4f}) -> {status}")
    return "\n".join(lines)

# CLI runner evaluating experiment gates and exiting with appropriate status code.
def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG regression gates on an experiment.")
    parser.add_argument("--run", type=str, required=True, help="Experiment ID to evaluate")
    args = parser.parse_args()
    tracker = ExperimentTracker()
    run = tracker.get_run(args.run)
    if not run:
        print(f"Error: Experiment run '{args.run}' not found.")
        sys.exit(1)
    combined = {**run.metrics, "latency_p95_ms": run.metadata.latency_p95_ms, "cost_usd": run.metadata.estimated_cost_usd}
    passed, reports = check_gates(combined, get_default_gates())
    print(format_gate_report(reports))
    if not passed:
        print("\n❌ RAG regression detected. Failing build.\n")
        sys.exit(1)
    print("\n✅ All regression gates passed successfully.\n")
    sys.exit(0)

if __name__ == "__main__":
    main()
