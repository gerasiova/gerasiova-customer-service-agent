"""Shared pytest fixtures and live-test gating."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.live tests when NEBIUS_API_KEY is missing."""
    if os.environ.get("NEBIUS_API_KEY"):
        return
    skip_live = pytest.mark.skip(reason="NEBIUS_API_KEY not set; skipping live tests")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
