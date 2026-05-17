"""Agent tools — each has a clear description, Pydantic schema, typed return."""

from typing import Annotated, Any

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field

from src.agent.data import get_dataframe
from src.agent.profile import Profile, load_profile


def _apply_filters(category: str | None = None, intent: str | None = None) -> pd.DataFrame:
    df = get_dataframe()
    if category is not None:
        mask: pd.Series = df["category"].str.upper() == category.upper()  # type: ignore[assignment]
        df = df.loc[mask]
    if intent is not None:
        mask = df["intent"].str.lower() == intent.lower()  # type: ignore[assignment]
        df = df.loc[mask]
    return df


class _Empty(BaseModel):
    pass


@tool(args_schema=_Empty)
def list_categories() -> list[str]:
    """Return the sorted list of unique top-level categories in the dataset
    (e.g. REFUND, ACCOUNT, ORDER). Use this when the user asks what
    categories exist or to enumerate the dataset's coarse structure."""
    return sorted(get_dataframe()["category"].unique().tolist())


class _ListIntentsArgs(BaseModel):
    category: str | None = Field(
        default=None,
        description="Optional category name (case-insensitive). If omitted, returns all intents.",
    )


@tool(args_schema=_ListIntentsArgs)
def list_intents(category: str | None = None) -> list[str]:
    """Return the sorted list of unique intents, optionally restricted to one
    category. Use to discover the fine-grained intents inside a category."""
    df = _apply_filters(category=category)
    return sorted(df["intent"].unique().tolist())


class _FilterArgs(BaseModel):
    category: str | None = Field(default=None, description="Category filter, case-insensitive.")
    intent: str | None = Field(default=None, description="Intent filter, case-insensitive.")


@tool(args_schema=_FilterArgs)
def count_rows(category: str | None = None, intent: str | None = None) -> int:
    """Count rows in the dataset matching the optional category and/or intent
    filters. With no filters, returns total dataset size. Use for any
    'how many' question."""
    return int(len(_apply_filters(category=category, intent=intent)))


class _GetExamplesArgs(BaseModel):
    category: str | None = Field(default=None, description="Category filter, case-insensitive.")
    intent: str | None = Field(default=None, description="Intent filter, case-insensitive.")
    n: int = Field(default=3, ge=1, le=20, description="Number of examples to sample (1-20).")


@tool(args_schema=_GetExamplesArgs)
def get_examples(
    category: str | None = None,
    intent: str | None = None,
    n: int = 3,
) -> list[dict[str, Any]]:
    """Return up to `n` randomly sampled example rows (instruction + response
    + category + intent) matching the filters. Use whenever the user asks to
    'show', 'see', or 'give examples of' something."""
    df = _apply_filters(category=category, intent=intent)
    if df.empty:
        return []
    sample = df.sample(n=min(n, len(df)))
    cols = ["instruction", "response", "category", "intent"]
    records: list[dict[str, Any]] = sample[cols].to_dict(orient="records")  # type: ignore[assignment]
    return records


class _DistributionArgs(BaseModel):
    field: str = Field(description="Column to group by (e.g. 'intent', 'category').")
    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")


@tool(args_schema=_DistributionArgs)
def get_distribution(
    field: str,
    category: str | None = None,
    intent: str | None = None,
) -> dict[str, int]:
    """Return a {value: count} mapping showing how rows are distributed over
    the given column, optionally restricted by category/intent. Use for
    'distribution of X' or 'breakdown by Y' questions."""
    df = _apply_filters(category=category, intent=intent)
    if field not in df.columns:
        raise ValueError(f"Unknown field {field!r}; available: {list(df.columns)}")
    return {str(k): int(v) for k, v in df[field].value_counts().items()}


@tool(args_schema=_Empty)
def dataset_info() -> dict[str, Any]:
    """Return high-level dataset metadata: total row count, columns, and
    number of unique categories/intents. Use at the start of a conversation
    or when the user asks what the dataset looks like."""
    df = get_dataframe()
    return {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "num_categories": int(df["category"].nunique()),  # type: ignore[arg-type]
        "num_intents": int(df["intent"].nunique()),  # type: ignore[arg-type]
    }


class _SearchArgs(BaseModel):
    keyword: str = Field(description="Substring to search for (case-insensitive).")
    n: int = Field(default=5, ge=1, le=20, description="Max number of hits to return.")


@tool(args_schema=_SearchArgs)
def search_instructions(keyword: str, n: int = 5) -> list[dict[str, Any]]:
    """Search user-instruction text for a substring (case-insensitive) and
    return up to `n` matching rows with their category/intent. Use this when
    the user describes something in natural language that doesn't match a
    known category/intent (e.g. 'people wanting their money back')."""
    df = get_dataframe()
    mask = df["instruction"].str.contains(keyword, case=False, na=False)
    hits = df.loc[mask].head(n)
    return hits[["instruction", "category", "intent"]].to_dict(orient="records")  # type: ignore[return-value]


class _SummarizeArgs(BaseModel):
    category: str | None = Field(default=None, description="Category to summarize.")
    intent: str | None = Field(default=None, description="Intent to summarize.")
    sample_size: int = Field(default=20, ge=5, le=50, description="Rows to feed the summarizer (5-50).")


def _summary_llm() -> Any:
    from src.agent.config import AGENT_MODEL
    from src.agent.llm import make_llm

    return make_llm(AGENT_MODEL, temperature=0.2)


@tool(args_schema=_SummarizeArgs)
def summarize_subset(
    category: str | None = None,
    intent: str | None = None,
    sample_size: int = 20,
) -> str:
    """Sample rows matching the filters and produce a natural-language
    summary using an LLM. Use for open-ended 'summarize / describe / how do
    agents typically respond' questions. Not for counting or listing."""
    df = _apply_filters(category=category, intent=intent)
    if df.empty:
        return "No rows match the given filters."
    sample = df.sample(n=min(sample_size, len(df)), random_state=42)
    body = "\n".join(f"USER: {u}\nAGENT: {a}" for u, a in zip(sample["instruction"], sample["response"], strict=True))
    prompt = (
        f"You are summarizing customer-service dataset rows for "
        f"category={category!r}, intent={intent!r}. Produce a concise 4-6 sentence summary "
        f"capturing common themes, tones, and patterns. Do not invent statistics.\n\nRows:\n{body}"
    )
    return _summary_llm().invoke(prompt).content


@tool
def get_profile(config: Annotated[RunnableConfig, InjectedToolArg]) -> Profile:
    """Return the distilled profile the agent has built for the current user:
    known facts, preferences, and topics of interest. Use when the user asks
    what you remember about them or what their profile looks like."""
    session = (config.get("configurable") or {}).get("thread_id", "default")
    return load_profile(session)
