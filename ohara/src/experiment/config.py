# Declarative experiment configuration schema with YAML/JSON support.
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field

class ChunkerConfig(BaseModel):
    strategy: str = Field(default="recursive", description="fixed | recursive | header | parent_child | code | semantic")
    chunk_size: int = 512
    overlap: int = 50
    small_chunk_size: int = 256
    parent_chunk_size: int = 1024
    threshold: float = 0.75

class EmbeddingConfig(BaseModel):
    model: str = "all-MiniLM-L6-v2"
    batch_size: int = 32

class RetrieverConfig(BaseModel):
    method: str = Field(default="hybrid", description="bm25 | dense | hybrid")
    top_k: int = 20
    rrf_k: int = 60

class RerankerConfig(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5

class GeneratorConfig(BaseModel):
    provider: str = "deepseek"
    model: str = "deepseek-chat"
    temperature: float = 0.1
    max_tokens: int = 1024

class ExperimentConfig(BaseModel):
    experiment_id: str
    description: str = ""
    dataset_path: str = "eval_data/qa_pairs.json"
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)

    # Load configuration from a YAML file.
    @classmethod
    def from_yaml(cls, file_path: str) -> "ExperimentConfig":
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)

    # Save configuration to a YAML file.
    def to_yaml(self, file_path: str) -> None:
        with open(file_path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)

    # Create config from raw dictionary.
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        return cls.model_validate(data)
