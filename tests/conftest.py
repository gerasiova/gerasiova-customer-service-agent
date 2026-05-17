"""Shared pytest fixtures and live-test gating."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def isolated_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect profile and checkpointer writes to a temp directory for every test."""
    import src.agent.memory as memory_mod
    import src.agent.profile as profile_mod

    monkeypatch.setattr(profile_mod, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(memory_mod, "SESSIONS_DIR", tmp_path)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.live tests when NEBIUS_API_KEY is missing."""
    if os.environ.get("NEBIUS_API_KEY"):
        return
    skip_live = pytest.mark.skip(reason="NEBIUS_API_KEY not set; skipping live tests")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
