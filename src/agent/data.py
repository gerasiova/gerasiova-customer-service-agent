"""Loads the Bitext customer-support dataset into a cached DataFrame."""

from functools import lru_cache
from typing import cast

import pandas as pd
from datasets import DatasetDict
from datasets import load_dataset as hf_load_dataset

from src.agent.config import DATA_DIR, DATASET_NAME


def load_dataset() -> pd.DataFrame:
    """Download the dataset (cached on disk) and return it as a DataFrame."""
    ds = cast(DatasetDict, hf_load_dataset(DATASET_NAME, cache_dir=str(DATA_DIR)))
    split = next(iter(ds.values()))
    return cast(pd.DataFrame, split.to_pandas())


@lru_cache(maxsize=1)
def get_dataframe() -> pd.DataFrame:
    """Return a process-wide cached copy of the dataset DataFrame."""
    return load_dataset()
