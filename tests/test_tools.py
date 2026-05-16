"""Tests for analytical tools backed by the cached DataFrame."""

from src.agent.tools import (
    count_rows,
    dataset_info,
    get_distribution,
    get_examples,
    list_categories,
    list_intents,
)


def test_list_categories_returns_known_categories() -> None:
    cats = list_categories.invoke({})
    assert "REFUND" in cats
    assert "ACCOUNT" in cats


def test_list_intents_filtered_by_category() -> None:
    intents = list_intents.invoke({"category": "REFUND"})
    assert all(isinstance(i, str) for i in intents)
    assert len(intents) > 0


def test_count_rows_no_filters_returns_total() -> None:
    n = count_rows.invoke({})
    assert n > 1000


def test_count_rows_with_intent_filter() -> None:
    total = count_rows.invoke({})
    sub = count_rows.invoke({"intent": "get_refund"})
    assert 0 < sub < total


def test_get_examples_returns_n_rows() -> None:
    examples = get_examples.invoke({"category": "REFUND", "n": 3})
    assert len(examples) == 3
    assert "instruction" in examples[0]


def test_get_distribution_sums_to_subset_count() -> None:
    dist = get_distribution.invoke({"field": "intent", "category": "ACCOUNT"})
    assert isinstance(dist, dict)
    assert sum(dist.values()) == count_rows.invoke({"category": "ACCOUNT"})


def test_dataset_info_returns_schema() -> None:
    info = dataset_info.invoke({})
    assert "total_rows" in info
    assert "columns" in info
