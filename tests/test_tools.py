"""Tests for analytical tools backed by the cached DataFrame."""

from typing import Any

import pytest

from src.agent.tools import (
    count_rows,
    dataset_info,
    get_distribution,
    get_examples,
    get_profile,
    list_categories,
    list_intents,
    search_instructions,
    summarize_subset,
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


def test_search_instructions_finds_substring_hits() -> None:
    hits = search_instructions.invoke({"keyword": "money back", "n": 5})
    assert 0 < len(hits) <= 5
    assert all("money back" in h["instruction"].lower() for h in hits)


def test_summarize_subset_uses_injected_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeLLM:
        def invoke(self, _prompt: str) -> Any:
            class R:
                content = "Summary text."

            return R()

    monkeypatch.setattr("src.agent.tools._summary_llm", lambda: FakeLLM())
    out = summarize_subset.invoke({"category": "FEEDBACK", "sample_size": 5})
    assert "Summary text." in out


def test_summarize_subset_schema_has_no_focus_field() -> None:
    from src.agent.tools import _SummarizeArgs

    assert "focus" not in _SummarizeArgs.model_fields


def test_summarize_subset_prompt_includes_both_sides(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []

    class FakeLLM:
        def invoke(self, prompt: str) -> Any:
            captured.append(prompt)

            class R:
                content = "ok"

            return R()

    monkeypatch.setattr("src.agent.tools._summary_llm", lambda: FakeLLM())
    summarize_subset.invoke({"category": "FEEDBACK", "sample_size": 5})
    assert "USER:" in captured[0]
    assert "AGENT:" in captured[0]


def test_get_profile_returns_session_profile(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import profile as profile_mod

    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)
    profile_mod.save_profile("sess-42", {"facts": ["user prefers refunds"], "topics": ["REFUND"]})

    result = get_profile.invoke({}, config={"configurable": {"thread_id": "sess-42"}})
    assert result["facts"] == ["user prefers refunds"]
    assert result["topics"] == ["REFUND"]


def test_get_profile_returns_empty_for_unknown_session(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import profile as profile_mod

    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)

    result = get_profile.invoke({}, config={"configurable": {"thread_id": "no-such-session"}})
    assert result == {"facts": [], "topics": []}
