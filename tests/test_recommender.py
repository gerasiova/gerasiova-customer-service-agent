"""Tests for the query recommender."""

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage

from src.agent import recommender as rec_mod
from src.agent.recommender import recommend


def test_recommend_returns_string(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import profile as profile_mod

    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = MagicMock(content="What is the distribution of REFUND intents?")
    monkeypatch.setattr(rec_mod, "make_llm", lambda *a, **kw: fake_llm)

    history = [HumanMessage(content="Show me 3 refund examples")]
    result = recommend(history, "test-session")
    assert isinstance(result, str)
    assert len(result) > 0


def test_recommend_uses_last_six_messages(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import profile as profile_mod

    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = MagicMock(content="A suggestion.")
    monkeypatch.setattr(rec_mod, "make_llm", lambda *a, **kw: fake_llm)

    # 10 messages — only last 6 should be included in the prompt
    history = [HumanMessage(content=f"msg {i}") for i in range(10)]
    recommend(history, "test-session")

    call_args = fake_llm.invoke.call_args[0][0]
    assert "msg 3" not in call_args  # msg 0..3 should be excluded (only last 6 kept)
    assert "msg 4" in call_args  # msg 4 is the first of the last 6
    assert "msg 9" in call_args  # last message should be included


def test_recommend_refine_context_appears_in_prompt(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import profile as profile_mod

    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = MagicMock(content="Show 5 REFUND examples.")
    monkeypatch.setattr(rec_mod, "make_llm", lambda *a, **kw: fake_llm)

    history = [HumanMessage(content="I'd rather see examples instead.")]
    original = "What is the distribution of REFUND intents?"
    recommend(history, "test-session", refine_context=original)

    call_args = fake_llm.invoke.call_args[0][0]
    assert original in call_args
