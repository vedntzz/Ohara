# Unit tests for local ExperimentTracker storage and retrieval.
import os
import shutil
import tempfile
import pytest
from src.experiment.config import ExperimentConfig
from src.experiment.tracker import ExperimentRun, ExperimentTracker, RunMetadata

class TestExperimentTracker:
    # Set up temporary directory for tracker tests.
    def setup_method(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.tracker = ExperimentTracker(base_dir=self.tmp_dir)

    # Clean up temporary directory after tests.
    def teardown_method(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    # Test saving and loading a complete experiment run.
    def test_save_and_get_run(self):
        cfg = ExperimentConfig(experiment_id="exp_test_tracker")
        meta = RunMetadata(experiment_id="exp_test_tracker", latency_p95_ms=320.5, total_tokens=1500)
        run = ExperimentRun(metadata=meta, config=cfg, metrics={"recall_at_5": 0.92, "faithfulness": 0.88})
        self.tracker.save_run(run)
        loaded = self.tracker.get_run("exp_test_tracker")
        assert loaded is not None
        assert loaded.metadata.experiment_id == "exp_test_tracker"
        assert loaded.metadata.latency_p95_ms == 320.5
        assert loaded.metrics["recall_at_5"] == 0.92

    # Test listing recorded experiment IDs.
    def test_list_runs(self):
        cfg1 = ExperimentConfig(experiment_id="exp_alpha")
        cfg2 = ExperimentConfig(experiment_id="exp_beta")
        self.tracker.save_run(ExperimentRun(metadata=RunMetadata(experiment_id="exp_alpha"), config=cfg1))
        self.tracker.save_run(ExperimentRun(metadata=RunMetadata(experiment_id="exp_beta"), config=cfg2))
        runs = self.tracker.list_runs()
        assert "exp_alpha" in runs
        assert "exp_beta" in runs
        assert len(runs) == 2

    # Test retrieving non-existent run returns None.
    def test_get_nonexistent_run(self):
        assert self.tracker.get_run("non_existent_exp_id") is None
