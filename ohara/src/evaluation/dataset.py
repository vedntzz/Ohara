"""
Evaluation dataset loader and filtering.

Loads QA pairs from JSON, validates with Pydantic, and provides
filtering by question type.
"""

import json
import os
from typing import Iterator, List

from pydantic import BaseModel, Field


DEFAULT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "eval_data", "qa_pairs.json"
)


class EvalPair(BaseModel):
    """A single evaluation question-answer pair."""
    id: str
    question: str
    expected_answer: str
    relevant_doc_ids: List[str] = Field(default_factory=list)
    question_type: str


class EvalDataset:
    """Loads and filters evaluation QA pairs from a JSON file."""

    def __init__(self, path: str = DEFAULT_PATH) -> None:
        """Load and validate QA pairs from the given JSON path.

        Args:
            path: Path to the qa_pairs.json file.
        """
        self._pairs = self._load(path)

    def _load(self, path: str) -> List[EvalPair]:
        """Read and validate QA pairs from JSON.

        Args:
            path: Path to the JSON file.

        Returns:
            List of validated EvalPair instances.
        """
        with open(path, "r") as f:
            raw = json.load(f)
        return [EvalPair(**entry) for entry in raw]

    def filter_by_type(self, question_type: str) -> List[EvalPair]:
        """Return pairs matching the given question type.

        Args:
            question_type: Type to filter by (e.g. 'factual', 'conceptual').

        Returns:
            Filtered list of EvalPair.
        """
        return [p for p in self._pairs if p.question_type == question_type]

    def __len__(self) -> int:
        """Return the number of QA pairs."""
        return len(self._pairs)

    def __iter__(self) -> Iterator[EvalPair]:
        """Iterate over QA pairs."""
        return iter(self._pairs)
