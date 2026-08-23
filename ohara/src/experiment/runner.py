# Pipeline runner executing Document -> Chunk -> Embed -> Retrieve -> Rerank -> Generate.
import time
from typing import Any, Dict, List, Optional
from loguru import logger
from src.experiment.config import ExperimentConfig
from src.generation.generator import generate
from src.ingestion.chunkers.selector import get_chunker_by_name
from src.models import Chunk, Document, RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline
from src.storage.bm25_store import BM25Store
from src.storage.embedder import embed_batch
from src.storage.vector_store import VectorStore

class PipelineRunner:
    # Orchestrator for end-to-end experiment pipeline execution.
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.vector_store: Optional[VectorStore] = None
        self.bm25_store: Optional[BM25Store] = None
        self.retrieval_pipeline: Optional[RetrievalPipeline] = None
        self.chunks: List[Chunk] = []

    # Ingest and index documents according to experiment configuration.
    def ingest_documents(self, documents: List[Document]) -> Dict[str, Any]:
        t0 = time.time()
        chunker = self._build_chunker()
        self.chunks = []
        for doc in documents:
            self.chunks.extend(chunker.chunk(doc))
        self._populate_embeddings(self.chunks)
        self._init_and_populate_stores(self.chunks)
        duration_ms = round((time.time() - t0) * 1000, 2)
        logger.info("Ingested {} docs into {} chunks in {:.1f}ms", len(documents), len(self.chunks), duration_ms)
        return {"total_chunks": len(self.chunks), "ingestion_time_ms": duration_ms}

    # Instantiate chunker strategy from config.
    def _build_chunker(self):
        c = self.config.chunker
        return get_chunker_by_name(
            c.strategy, chunk_size=c.chunk_size, overlap=c.overlap,
            small_chunk_size=c.small_chunk_size, parent_chunk_size=c.parent_chunk_size,
            threshold=c.threshold,
        )

    # Compute and assign vector embeddings for chunks.
    def _populate_embeddings(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.content for c in chunks]
        embs = embed_batch(texts, batch_size=self.config.embedding.batch_size)
        for chunk, emb in zip(chunks, embs):
            chunk.embedding = emb

    # Initialize in-memory / persistent vector and BM25 stores.
    def _init_and_populate_stores(self, chunks: List[Chunk]) -> None:
        self.vector_store = VectorStore(path=f"./data/exp_{self.config.experiment_id}_chroma")
        self.bm25_store = BM25Store(path=f"./data/exp_{self.config.experiment_id}_bm25.pkl")
        self.vector_store.clear()
        self.bm25_store.clear()
        self.vector_store.add_chunks(chunks)
        self.bm25_store.add_chunks(chunks)
        self.retrieval_pipeline = RetrievalPipeline(self.vector_store, self.bm25_store)

    # Execute retrieval and optional generation for a single query.
    def run_query(self, query: str) -> Dict[str, Any]:
        if not self.retrieval_pipeline:
            raise RuntimeError("Pipeline stores not initialized. Call ingest_documents() first.")
        ret_method = self._resolve_retrieval_method()
        t_ret_start = time.time()
        ret_out = self.retrieval_pipeline.retrieve(query, method=ret_method)
        results = ret_out["results"][:self.config.retriever.top_k]
        ret_time_ms = round((time.time() - t_ret_start) * 1000, 2)
        answer, gen_time_ms = self._handle_generation(query, results)
        return {
            "query": query, "results": results, "answer": answer,
            "retrieval_time_ms": ret_time_ms, "generation_time_ms": gen_time_ms,
        }

    # Determine method string for retrieval pipeline.
    def _resolve_retrieval_method(self) -> str:
        if self.config.reranker.enabled:
            return "full"
        method_map = {"bm25": "bm25", "dense": "vector", "vector": "vector", "hybrid": "hybrid"}
        return method_map.get(self.config.retriever.method.lower(), "hybrid")

    # Generate answer if LLM model is configured.
    def _handle_generation(self, query: str, results: List[RetrievalResult]) -> (str, float):
        if not self.config.generator or not self.config.generator.model:
            return "", 0.0
        t0 = time.time()
        answer = generate(query, results, model=self.config.generator.model)
        gen_ms = round((time.time() - t0) * 1000, 2)
        return answer, gen_ms
