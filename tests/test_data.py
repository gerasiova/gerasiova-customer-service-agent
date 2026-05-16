"""Tests for dataset loading and caching."""

import pandas as pd

from src.agent.data import get_dataframe, load_dataset


def test_load_dataset_returns_dataframe() -> None:
    df = load_dataset()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_dataset_has_expected_columns() -> None:
    df = load_dataset()
    for col in ("instruction", "category", "intent", "response"):
        assert col in df.columns


def test_get_dataframe_is_cached() -> None:
    df1 = get_dataframe()
    df2 = get_dataframe()
    assert df1 is df2
