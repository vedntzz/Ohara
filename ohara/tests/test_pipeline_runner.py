# Unit tests for PipelineRunner experiment execution.
from unittest.mock import MagicMock, patch
import pytest
from src.experiment.config import ChunkerConfig, ExperimentConfig, GeneratorConfig, RerankerConfig, RetrieverConfig
from src.experiment.runner import PipelineRunner
from src.models import Chunk, ChunkMetadata, Document, RetrievalResult, SourceType

class TestPipelineRunner:
    # Test runner initialization from config.
    def test_runner_init(self):
        cfg = ExperimentConfig(experiment_id="test_runner_01")
        runner = PipelineRunner(cfg)
        assert runner.config.experiment_id == "test_runner_01"
        assert runner.vector_store is None

    # Test chunker strategy instantiation helper.
    def test_build_chunker(self):
        cfg = ExperimentConfig(experiment_id="test_chunker", chunker=ChunkerConfig(strategy="semantic", threshold=0.6))
        runner = PipelineRunner(cfg)
        chunker = runner._build_chunker()
        assert chunker.__class__.__name__ == "SemanticChunker"
        assert chunker.threshold == 0.6

    # Test retrieval method name resolution.
    def test_resolve_retrieval_method(self):
        cfg_rerank = ExperimentConfig(experiment_id="t1", reranker=RerankerConfig(enabled=True))
        assert PipelineRunner(cfg_rerank)._resolve_retrieval_method() == "full"
        cfg_bm25 = ExperimentConfig(experiment_id="t2", reranker=RerankerConfig(enabled=False), retriever=RetrieverConfig(method="bm25"))
        assert PipelineRunner(cfg_bm25)._resolve_retrieval_method() == "bm25"
        cfg_dense = ExperimentConfig(experiment_id="t3", reranker=RerankerConfig(enabled=False), retriever=RetrieverConfig(method="dense"))
        assert PipelineRunner(cfg_dense)._resolve_retrieval_method() == "vector"

    # Test query execution with mocked stores.
    def test_run_query_mocked(self):
        cfg = ExperimentConfig(experiment_id="test_query", reranker=RerankerConfig(enabled=False), generator=GeneratorConfig(model=""))
        runner = PipelineRunner(cfg)
        meta = ChunkMetadata(source_type=SourceType.TEXT, source_path="d.txt", title="D", chunk_index=0, last_modified="2026-08-23T00:00:00")
        chunk = Chunk(chunk_id="c1", content="Sample doc", token_count=5, source_document_id="d1", chunk_index=0, chunking_strategy="fixed", metadata=meta)
        res = RetrievalResult(chunk=chunk, score=0.95, retrieval_method="hybrid")
        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = {"results": [res], "timing_ms": 12.5}
        runner.retrieval_pipeline = mock_retrieval
        out = runner.run_query("test query")
        assert out["query"] == "test query"
        assert len(out["results"]) == 1
        assert out["retrieval_time_ms"] >= 0.0
