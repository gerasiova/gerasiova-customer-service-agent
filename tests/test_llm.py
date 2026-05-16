"""Tests for the LLM client factory."""

import pytest

from src.agent import llm as llm_mod
from src.agent.llm import make_llm


def test_make_llm_raises_when_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_mod, "NEBIUS_API_KEY", "")
    with pytest.raises(RuntimeError, match="NEBIUS_API_KEY is not set"):
        make_llm("some-model")
