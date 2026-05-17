"""Tests for per-session user profile load/save/update."""

from pathlib import Path
from typing import Any

import pytest

from src.agent import profile as profile_mod
from src.agent.profile import load_profile, save_profile, update_profile


def test_profile_writes_are_isolated_from_real_sessions_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profile writes during tests must not reach the real sessions/ directory."""

    class FakeLLM:
        def with_structured_output(self, _: Any) -> "FakeLLM":
            return self

        def invoke(self, _: Any) -> Any:
            return profile_mod._Profile(facts=[], topics=[])

    monkeypatch.setattr(profile_mod, "_profile_llm", lambda: FakeLLM())

    canary = "canary-must-not-appear-in-real-sessions"
    real_file = Path("sessions") / f"{canary}.profile.json"
    real_file.unlink(missing_ok=True)  # remove any artifact from a previous failed run

    update_profile(canary, "test isolation check")

    assert not real_file.exists(), "Test wrote to real sessions dir — tests must use isolated tmp directories."


def test_load_returns_empty_for_new_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)
    assert load_profile("brand-new") == {"facts": [], "topics": []}


def test_save_then_load_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)
    save_profile("s1", {"facts": ["likes refunds"], "topics": ["REFUND"]})
    assert load_profile("s1")["facts"] == ["likes refunds"]


def test_update_profile_merges_via_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)

    class FakeLLM:
        def with_structured_output(self, _schema: Any) -> "FakeLLM":
            return self

        def invoke(self, _prompt: str) -> Any:
            return profile_mod._Profile(facts=["calls themselves Tony"], topics=["REFUND"])

    monkeypatch.setattr(profile_mod, "_profile_llm", lambda: FakeLLM())
    result = update_profile("s2", user_msg="My name is Tony, interested in refunds.")
    assert "calls themselves Tony" in result["facts"]
    assert "REFUND" in result["topics"]
