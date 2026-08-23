# Evaluation dataset loader and category filtering.
import json
import os
from typing import Any, Dict, Iterator, List, Optional
from pydantic import BaseModel, Field

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "eval_data", "categorized_benchmark.json")
FALLBACK_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "eval_data", "qa_pairs.json")

class EvalPair(BaseModel):
    id: str
    question: str
    expected_answer: str
    relevant_doc_ids: List[str] = Field(default_factory=list)
    category: str = Field(default="factual")
    question_type: Optional[str] = None

    # Handle legacy question_type attribute.
    def model_post_init(self, __context: Any) -> None:
        if self.question_type and not self.category:
            self.category = self.question_type

class EvalDataset:
    # Loads and filters evaluation QA pairs from a JSON dataset.
    def __init__(self, path: str = DEFAULT_PATH):
        resolved_path = path if os.path.exists(path) else FALLBACK_PATH
        self._pairs = self._load(resolved_path)

    # Read and parse QA pairs from JSON.
    def _load(self, path: str) -> List[EvalPair]:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [EvalPair(**entry) for entry in raw]

    # Return pairs matching a specific category.
    def filter_by_category(self, category: str) -> List[EvalPair]:
        return [p for p in self._pairs if p.category == category]

    # Return pairs matching legacy question_type.
    def filter_by_type(self, q_type: str) -> List[EvalPair]:
        return [p for p in self._pairs if p.category == q_type or p.question_type == q_type]

    # Return total number of items in dataset.
    def __len__(self) -> int:
        return len(self._pairs)

    # Iterate over dataset pairs.
    def __iter__(self) -> Iterator[EvalPair]:
        return iter(self._pairs)
