"""Tests for the SqliteSaver checkpointer context manager."""

from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent import memory as memory_mod
from src.agent.memory import open_checkpointer


def test_open_checkpointer_yields_sqlite_saver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory_mod, "SESSIONS_DIR", tmp_path)
    with open_checkpointer() as saver:
        assert isinstance(saver, SqliteSaver)


def test_open_checkpointer_creates_db_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory_mod, "SESSIONS_DIR", tmp_path)
    with open_checkpointer():
        assert (tmp_path / "checkpoints.sqlite").exists()
