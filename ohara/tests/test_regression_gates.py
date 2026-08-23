# Unit tests for CI/CD regression gates evaluation.
import pytest
from src.evaluation.gates import (
    RegressionGate, check_against_baseline, check_gates, format_gate_report, get_default_gates,
)

class TestRegressionGates:
    # Test single regression gate evaluation operators.
    def test_gate_evaluation_operators(self):
        g_ge = RegressionGate(metric_name="recall", operator=">=", threshold=0.8)
        assert g_ge.evaluate(0.85) is True
        assert g_ge.evaluate(0.80) is True
        assert g_ge.evaluate(0.75) is False
        g_le = RegressionGate(metric_name="latency", operator="<=", threshold=1000.0)
        assert g_le.evaluate(850.0) is True
        assert g_le.evaluate(1200.0) is False

    # Test checking full metric payload against default gates.
    def test_check_gates_pass_and_fail(self):
        passing_metrics = {"recall_at_5": 0.88, "faithfulness": 0.92, "mrr": 0.78, "latency_p95_ms": 650.0}
        passed, reports = check_gates(passing_metrics, get_default_gates())
        assert passed is True
        assert all(r["passed"] for r in reports)
        failing_metrics = {"recall_at_5": 0.60, "faithfulness": 0.92, "mrr": 0.78, "latency_p95_ms": 650.0}
        passed_fail, reports_fail = check_gates(failing_metrics, get_default_gates())
        assert passed_fail is False

    # Test evaluation against gold baseline metrics with degradation threshold.
    def test_check_against_baseline(self):
        baseline = {"recall_at_5": 0.90, "faithfulness": 0.90}
        current_good = {"recall_at_5": 0.89, "faithfulness": 0.91}
        passed, _ = check_against_baseline(current_good, baseline, max_drop_pct=0.05)
        assert passed is True
        current_degraded = {"recall_at_5": 0.75, "faithfulness": 0.90}
        passed_deg, _ = check_against_baseline(current_degraded, baseline, max_drop_pct=0.05)
        assert passed_deg is False

    # Test format gate report output string.
    def test_format_gate_report(self):
        reports = [{"metric": "recall_at_5", "value": 0.92, "operator": ">=", "threshold": 0.80, "passed": True}]
        out = format_gate_report(reports)
        assert "PASSED" in out
        assert "recall_at_5" in out
