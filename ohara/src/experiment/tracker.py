# Local MLflow-style experiment tracker saving run configs, metrics, and artifacts.
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field
from src import config
from src.experiment.config import ExperimentConfig

# Get current git commit hash if available.
def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"

class RunMetadata(BaseModel):
    experiment_id: str
    git_commit: str = Field(default_factory=_get_git_commit)
    timestamp: str = Field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

class ExperimentRun(BaseModel):
    metadata: RunMetadata
    config: ExperimentConfig
    metrics: Dict[str, float] = Field(default_factory=dict)
    artifacts: Dict[str, Any] = Field(default_factory=dict)

class ExperimentTracker:
    # Local zero-dependency run logger and artifact store.
    def __init__(self, base_dir: str = config.EXPERIMENTS_DIR):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    # Save a complete experiment run to disk.
    def save_run(self, run: ExperimentRun) -> str:
        run_dir = os.path.join(self.base_dir, run.metadata.experiment_id)
        os.makedirs(run_dir, exist_ok=True)
        run.config.to_yaml(os.path.join(run_dir, "config.yaml"))
        self._write_json(os.path.join(run_dir, "metadata.json"), run.metadata.model_dump())
        self._write_json(os.path.join(run_dir, "metrics.json"), run.metrics)
        if run.artifacts:
            self._write_json(os.path.join(run_dir, "artifacts.json"), run.artifacts)
        return run_dir

    # Helper writing formatted JSON to a file path.
    def _write_json(self, path: str, data: Any) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # Load a recorded experiment run by its ID.
    def get_run(self, experiment_id: str) -> Optional[ExperimentRun]:
        run_dir = os.path.join(self.base_dir, experiment_id)
        if not os.path.exists(run_dir):
            return None
        cfg = ExperimentConfig.from_yaml(os.path.join(run_dir, "config.yaml"))
        meta = RunMetadata(**self._read_json(os.path.join(run_dir, "metadata.json")))
        metrics = self._read_json(os.path.join(run_dir, "metrics.json"))
        art_path = os.path.join(run_dir, "artifacts.json")
        artifacts = self._read_json(art_path) if os.path.exists(art_path) else {}
        return ExperimentRun(metadata=meta, config=cfg, metrics=metrics, artifacts=artifacts)

    # Helper reading and parsing JSON from a file.
    def _read_json(self, path: str) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # List all recorded experiment IDs in the tracker directory.
    def list_runs(self) -> List[str]:
        if not os.path.exists(self.base_dir):
            return []
        return sorted([d for d in os.listdir(self.base_dir) if os.path.isdir(os.path.join(self.base_dir, d))])
