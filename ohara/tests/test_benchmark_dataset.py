# Unit tests for EvalDataset loader and category filtering.
import os
import pytest
from src.evaluation.dataset import EvalDataset

class TestBenchmarkDataset:
    # Test loading default categorized benchmark dataset.
    def test_load_default_benchmark(self):
        dataset = EvalDataset()
        assert len(dataset) >= 50
        categories = {p.category for p in dataset}
        expected = {"factual", "multi_hop", "unanswerable", "keyword", "semantic"}
        assert expected.issubset(categories)

    # Test filtering dataset by question category.
    def test_filter_by_category(self):
        dataset = EvalDataset()
        factual = dataset.filter_by_category("factual")
        multi_hop = dataset.filter_by_category("multi_hop")
        unanswerable = dataset.filter_by_category("unanswerable")
        assert len(factual) == 10
        assert len(multi_hop) == 10
        assert len(unanswerable) == 10

    # Test unanswerable questions have empty relevant doc lists.
    def test_unanswerable_empty_docs(self):
        dataset = EvalDataset()
        for p in dataset.filter_by_category("unanswerable"):
            assert len(p.relevant_doc_ids) == 0

    # Test dataset iteration protocol.
    def test_dataset_iteration(self):
        dataset = EvalDataset()
        count = 0
        for pair in dataset:
            assert pair.id.startswith("cat_") or pair.id.startswith("q_")
            assert len(pair.question) > 0
            count += 1
        assert count == len(dataset)
