# Tests for ExperimentConfig schema, validation, and YAML serialization.
import os
import tempfile
import pytest
from src.experiment.config import (
    ChunkerConfig,
    EmbeddingConfig,
    ExperimentConfig,
    GeneratorConfig,
    RerankerConfig,
    RetrieverConfig,
)

class TestExperimentConfig:
    # Test creating default ExperimentConfig instance.
    def test_default_config_creation(self):
        cfg = ExperimentConfig(experiment_id="test_exp_001")
        assert cfg.experiment_id == "test_exp_001"
        assert cfg.chunker.strategy == "recursive"
        assert cfg.retriever.method == "hybrid"
        assert cfg.reranker.enabled is True

    # Test custom configuration options.
    def test_custom_config_values(self):
        cfg = ExperimentConfig(
            experiment_id="custom_exp",
            chunker=ChunkerConfig(strategy="semantic", threshold=0.8),
            retriever=RetrieverConfig(method="bm25", top_k=10),
            generator=GeneratorConfig(provider="deepseek", model="deepseek-chat"),
        )
        assert cfg.chunker.strategy == "semantic"
        assert cfg.chunker.threshold == 0.8
        assert cfg.retriever.method == "bm25"
        assert cfg.generator.provider == "deepseek"

    # Test YAML roundtrip serialization.
    def test_yaml_roundtrip(self):
        cfg = ExperimentConfig(
            experiment_id="yaml_test",
            description="Testing YAML serialization",
            chunker=ChunkerConfig(strategy="parent_child", parent_chunk_size=1024),
        )
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cfg.to_yaml(tmp_path)
            loaded = ExperimentConfig.from_yaml(tmp_path)
            assert loaded.experiment_id == cfg.experiment_id
            assert loaded.chunker.strategy == "parent_child"
            assert loaded.chunker.parent_chunk_size == 1024
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # Test dictionary loading via from_dict.
    def test_from_dict(self):
        raw = {
            "experiment_id": "dict_test",
            "chunker": {"strategy": "fixed", "chunk_size": 256},
            "generator": {"provider": "kimi", "model": "moonshot-v1-32k"},
        }
        cfg = ExperimentConfig.from_dict(raw)
        assert cfg.experiment_id == "dict_test"
        assert cfg.chunker.chunk_size == 256
        assert cfg.generator.model == "moonshot-v1-32k"
