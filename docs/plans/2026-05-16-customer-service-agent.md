# Customer Service Data Analyst Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project conventions** (see `CLAUDE.md`):
> - All artifacts in English (code, docstrings, commits, docs).
> - Invoke tools via `.venv/bin/<tool>` — never rely on global installs or shell activation in commits/CI.
> - Strict Red-Green TDD: write the test, run pytest and confirm RED, implement minimum, run pytest and confirm GREEN, commit.
> - After every code change run **all four** post-generation checks; they must all pass before committing: `ruff format`, `ruff check`, `pyright`, `pytest`.
> - No `from __future__` imports, no legacy compatibility shims. Python 3.12 native syntax (`X | None`, `list[str]`, etc.).
> - Architectural changes (module structure, public API, data schemas) require human approval — stop and ask.
> - Implementation starts **only after the human approves this plan**.

**Goal:** Build a LangGraph ReAct agent that answers structured / unstructured / out-of-scope questions about the Bitext customer-service dataset, with persistent memory and a FastMCP tool server.

**Architecture:** A pandas DataFrame loaded once from HuggingFace serves as the analytical backend. A LangGraph graph routes incoming queries (structured / unstructured / out-of-scope / recommend) before entering a ReAct loop that calls Pydantic-typed tools. `SqliteSaver` provides cross-restart conversation memory; a per-session JSON file stores a distilled user profile that an LLM node updates each turn. The same tools are re-exposed via FastMCP.

**Tech Stack:** Python 3.12, LangGraph, LangChain, `langchain-openai` (Nebius OpenAI-compatible endpoint), `langgraph-checkpoint-sqlite`, FastMCP, pandas, HuggingFace `datasets`, Pydantic v2, Streamlit (bonus), pytest, ruff, pyright.

**Model choice (Nebius Token Factory):**
- Router + profile updater: `meta-llama/Llama-3.1-8B-Instruct` (cheap, fast, classification fits within 8B).
- Agent + summarizer: `Qwen/Qwen3-30B-A3B-Instruct-2507` (strong tool-use, good summarization).

---

## File Structure

```
assignment1.3/
├── .env.example                 # NEBIUS_API_KEY placeholder
├── .gitignore
├── pyproject.toml               # deps, ruff, pyright, pytest config
├── README.md                    # setup, CLI, MCP usage, architecture
├── main.py                      # CLI entry (--session)
├── mcp_server.py                # FastMCP entry
├── app.py                       # Streamlit UI (bonus A)
├── docs/
│   ├── plans/2026-05-16-customer-service-agent.md   # (this file)
│   └── tasks/{architecture,security,devex}.md
├── src/agent/
│   ├── __init__.py
│   ├── config.py                # model names, paths, env loading
│   ├── data.py                  # dataset loading, DataFrame singleton
│   ├── llm.py                   # Nebius client factory
│   ├── tools.py                 # Pydantic-typed @tool functions
│   ├── router.py                # router node (structured/unstructured/oos/recommend)
│   ├── profile.py               # user-profile load / update / save
│   ├── memory.py                # SqliteSaver context manager
│   ├── graph.py                 # LangGraph assembly + max-iter fallback
│   └── recommender.py           # bonus B
├── data/                        # dataset cache (gitignored)
├── sessions/                    # checkpoint DB + profile JSONs (gitignored)
└── tests/
    ├── conftest.py
    ├── test_data.py
    ├── test_tools.py
    ├── test_router.py           # uses @pytest.mark.live
    ├── test_profile.py
    └── test_graph.py            # uses @pytest.mark.live
```

**Responsibilities:**
- `data.py` — load + cache dataset, return DataFrame; no business logic.
- `tools.py` — all agent tools, each with `description`, Pydantic args schema, typed return.
- `router.py` — single LLM call classifying the query, no tool selection.
- `graph.py` — wires nodes (router → react / decline / recommend), enforces max iterations.
- `profile.py` — read/write `sessions/<session>.profile.json`, LLM-driven update.
- `memory.py` — SqliteSaver context manager bound to `sessions/checkpoints.sqlite`.

**Test-marker policy:** tests that hit the Nebius API (router classification, end-to-end graph) carry `@pytest.mark.live`. The default `pytest` run **skips** them unless `NEBIUS_API_KEY` is set; CI / offline runs use `pytest -m "not live"` (also the default if the key is absent).

---

## Task 0: Feature branch + tasks scaffolding

**Files:**
- Create: `docs/tasks/architecture.md`, `docs/tasks/security.md`, `docs/tasks/devex.md`

- [ ] **Step 1: Create feature branch**

```bash
git checkout -b feature/customer-service-agent
```

- [ ] **Step 2: Create `docs/tasks/architecture.md`**

```markdown
# Architecture Backlog

## Pending

- [ ] **Customer-service data-analyst agent** — see `docs/plans/2026-05-16-customer-service-agent.md`

## Done
```

- [ ] **Step 3: Create `docs/tasks/security.md`**

```markdown
# Security Backlog

## Pending

- [ ] **Secrets handling**: ensure `NEBIUS_API_KEY` is only loaded from `.env`; never logged.

## Done
```

- [ ] **Step 4: Create `docs/tasks/devex.md`**

```markdown
# Developer Experience Backlog

## Pending

- [ ] **Tooling**: ruff + pyright + pytest wired into `pyproject.toml` (handled in Task 1).

## Done
```

- [ ] **Step 5: Commit**

```bash
git add docs/plans docs/tasks
git commit -m "docs: plan and task backlog for CS agent"
```

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `src/agent/__init__.py`, `tests/__init__.py`, `tests/conftest.py`

- [ ] **Step 1: Write `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.env
data/
sessions/
.pytest_cache/
.ruff_cache/
```

- [ ] **Step 2: Write `.env.example`**

```
NEBIUS_API_KEY=your_key_here
NEBIUS_BASE_URL=https://api.studio.nebius.com/v1/
```

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[project]
name = "cs-agent"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "langgraph>=0.2.50",
    "langgraph-checkpoint-sqlite>=2.0.0",
    "langchain>=0.3.0",
    "langchain-openai>=0.2.0",
    "langchain-core>=0.3.0",
    "fastmcp>=2.0.0",
    "pandas>=2.2.0",
    "datasets>=3.0.0",
    "pydantic>=2.8.0",
    "python-dotenv>=1.0.0",
    "rich>=13.0.0",
]

[project.optional-dependencies]
ui = ["streamlit>=1.40.0"]
dev = [
    "pytest>=8.0.0",
    "pytest-mock>=3.14.0",
    "ruff>=0.6.0",
    "pyright>=1.1.380",
]

[tool.ruff]
line-length = 120

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]

[tool.pyright]
venvPath = "."
venv = ".venv"
include = ["src", "tests", "main.py", "mcp_server.py", "app.py"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "live: tests that call the Nebius API (auto-skipped when NEBIUS_API_KEY is unset)",
]
```

- [ ] **Step 4: Write `tests/conftest.py`**

```python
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
```

- [ ] **Step 5: Create empty `src/agent/__init__.py` and `tests/__init__.py`**

Both files: empty.

- [ ] **Step 6: Install dependencies**

```bash
.venv/bin/pip install -e ".[dev]"
```

Expected: all packages install cleanly.

- [ ] **Step 7: Verify tooling resolves**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```

Expected: ruff reports no issues, pyright reports no errors, pytest collects 0 tests and exits 0 (or 5 — "no tests ran" — both acceptable).

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .gitignore .env.example src/agent/__init__.py tests/__init__.py tests/conftest.py
git commit -m "chore: project scaffolding with ruff, pyright, pytest"
```

---

## Task 2: Dataset loading

**Files:**
- Create: `src/agent/config.py`, `src/agent/data.py`, `tests/test_data.py`

- [ ] **Step 1: Write the failing test**

`tests/test_data.py`:
```python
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
```

- [ ] **Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_data.py -v
```
Expected: `ModuleNotFoundError: No module named 'src.agent.data'`.

- [ ] **Step 3: Write `src/agent/config.py`**

```python
"""Project-wide configuration: paths, models, env-loaded secrets."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
SESSIONS_DIR: Path = PROJECT_ROOT / "sessions"
DATA_DIR.mkdir(exist_ok=True)
SESSIONS_DIR.mkdir(exist_ok=True)

DATASET_NAME: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

NEBIUS_API_KEY: str = os.environ.get("NEBIUS_API_KEY", "")
NEBIUS_BASE_URL: str = os.environ.get("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1/")

ROUTER_MODEL: str = "meta-llama/Llama-3.1-8B-Instruct"
AGENT_MODEL: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROFILE_MODEL: str = "meta-llama/Llama-3.1-8B-Instruct"

MAX_ITERATIONS: int = 12
```

- [ ] **Step 4: Write `src/agent/data.py`**

```python
"""Loads the Bitext customer-support dataset into a cached DataFrame."""

from functools import lru_cache

import pandas as pd
from datasets import load_dataset as hf_load_dataset

from src.agent.config import DATA_DIR, DATASET_NAME


def load_dataset() -> pd.DataFrame:
    """Download the dataset (cached on disk) and return it as a DataFrame."""
    ds = hf_load_dataset(DATASET_NAME, cache_dir=str(DATA_DIR))
    split = next(iter(ds.values()))
    return split.to_pandas()


@lru_cache(maxsize=1)
def get_dataframe() -> pd.DataFrame:
    """Return a process-wide cached copy of the dataset DataFrame."""
    return load_dataset()
```

- [ ] **Step 5: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_data.py -v
```
Expected: 3 passed. First run downloads the dataset; later runs use the local cache.

- [ ] **Step 6: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add src/agent/config.py src/agent/data.py tests/test_data.py
git commit -m "feat(data): load Bitext dataset into cached DataFrame"
```

---

## Task 3: LLM client

**Files:**
- Create: `src/agent/llm.py`

- [ ] **Step 1: Write `src/agent/llm.py`**

No standalone unit test — this is a thin factory; it is exercised indirectly through router/agent tests. Keep it minimal so behaviour is obvious by reading.

```python
"""Factory for Nebius Token Factory clients (OpenAI-compatible)."""

from typing import Any

from langchain_openai import ChatOpenAI

from src.agent.config import NEBIUS_API_KEY, NEBIUS_BASE_URL


def make_llm(model: str, temperature: float = 0.0, **kwargs: Any) -> ChatOpenAI:
    """Build a ChatOpenAI client pointing at Nebius Token Factory.

    Nebius exposes an OpenAI-compatible API, so ChatOpenAI works directly.
    """
    if not NEBIUS_API_KEY:
        raise RuntimeError("NEBIUS_API_KEY is not set (see .env.example)")
    return ChatOpenAI(
        model=model,
        api_key=NEBIUS_API_KEY,
        base_url=NEBIUS_BASE_URL,
        temperature=temperature,
        **kwargs,
    )
```

- [ ] **Step 2: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add src/agent/llm.py
git commit -m "feat(llm): Nebius Token Factory client factory"
```

---

## Task 4: Core tools (categories / intents / count / examples / distribution / info)

**Files:**
- Create: `src/agent/tools.py`, `tests/test_tools.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_tools.py`:
```python
"""Tests for analytical tools backed by the cached DataFrame."""

from src.agent.tools import (
    count_rows,
    dataset_info,
    get_distribution,
    get_examples,
    list_categories,
    list_intents,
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
```

- [ ] **Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_tools.py -v
```
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/agent/tools.py`**

```python
"""Agent tools — each has a clear description, Pydantic schema, typed return."""

from typing import Any

import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.agent.data import get_dataframe


def _apply_filters(category: str | None = None, intent: str | None = None) -> pd.DataFrame:
    df = get_dataframe()
    if category is not None:
        df = df[df["category"].str.upper() == category.upper()]
    if intent is not None:
        df = df[df["intent"].str.lower() == intent.lower()]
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
    return sample[cols].to_dict(orient="records")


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
    return df[field].value_counts().to_dict()


@tool(args_schema=_Empty)
def dataset_info() -> dict[str, Any]:
    """Return high-level dataset metadata: total row count, columns, and
    number of unique categories/intents. Use at the start of a conversation
    or when the user asks what the dataset looks like."""
    df = get_dataframe()
    return {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "num_categories": int(df["category"].nunique()),
        "num_intents": int(df["intent"].nunique()),
    }
```

- [ ] **Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_tools.py -v
```
Expected: 7 passed.

- [ ] **Step 5: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/agent/tools.py tests/test_tools.py
git commit -m "feat(tools): core analytics tools with Pydantic schemas"
```

---

## Task 5: Search and summarize tools

**Files:**
- Modify: `src/agent/tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Append failing tests**

Add to `tests/test_tools.py`:
```python
from src.agent.tools import search_instructions, summarize_subset


def test_search_instructions_finds_substring_hits() -> None:
    hits = search_instructions.invoke({"keyword": "money back", "n": 5})
    assert 0 < len(hits) <= 5
    assert all("money back" in h["instruction"].lower() for h in hits)


def test_summarize_subset_uses_injected_llm(monkeypatch: "pytest.MonkeyPatch") -> None:
    class FakeLLM:
        def invoke(self, _prompt: str) -> Any:
            class R:
                content = "Summary text."

            return R()

    monkeypatch.setattr("src.agent.tools._summary_llm", lambda: FakeLLM())
    out = summarize_subset.invoke({"category": "FEEDBACK", "sample_size": 5})
    assert "Summary text." in out
```

Also add `import pytest` at the top of the file if not already there.

- [ ] **Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_tools.py -v
```
Expected: `ImportError` for the new symbols.

- [ ] **Step 3: Extend `src/agent/tools.py`**

Append:
```python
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
    hits = df[mask].head(n)
    return hits[["instruction", "category", "intent"]].to_dict(orient="records")


class _SummarizeArgs(BaseModel):
    category: str | None = Field(default=None, description="Category to summarize.")
    intent: str | None = Field(default=None, description="Intent to summarize.")
    sample_size: int = Field(default=20, ge=5, le=50, description="Rows to feed the summarizer (5-50).")
    focus: str = Field(default="both", description="What to summarize: 'instructions', 'responses', or 'both'.")


def _summary_llm() -> Any:
    from src.agent.config import AGENT_MODEL
    from src.agent.llm import make_llm

    return make_llm(AGENT_MODEL, temperature=0.2)


@tool(args_schema=_SummarizeArgs)
def summarize_subset(
    category: str | None = None,
    intent: str | None = None,
    sample_size: int = 20,
    focus: str = "both",
) -> str:
    """Sample rows matching the filters and produce a natural-language
    summary using an LLM. Use for open-ended 'summarize / describe / how do
    agents typically respond' questions. Not for counting or listing."""
    df = _apply_filters(category=category, intent=intent)
    if df.empty:
        return "No rows match the given filters."
    sample = df.sample(n=min(sample_size, len(df)), random_state=42)
    if focus == "instructions":
        body = "\n".join(f"- {x}" for x in sample["instruction"])
    elif focus == "responses":
        body = "\n".join(f"- {x}" for x in sample["response"])
    else:
        body = "\n".join(
            f"USER: {u}\nAGENT: {a}" for u, a in zip(sample["instruction"], sample["response"], strict=True)
        )
    prompt = (
        f"You are summarizing customer-service dataset rows for "
        f"category={category!r}, intent={intent!r}. Produce a concise 4-6 sentence summary "
        f"capturing common themes, tones, and patterns. Do not invent statistics.\n\nRows:\n{body}"
    )
    return _summary_llm().invoke(prompt).content
```

- [ ] **Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_tools.py -v
```
Expected: 9 passed.

- [ ] **Step 5: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/agent/tools.py tests/test_tools.py
git commit -m "feat(tools): search and LLM-summarize tools"
```

---

## Task 6: Query router

**Files:**
- Create: `src/agent/router.py`, `tests/test_router.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_router.py`:
```python
"""Tests for the structured/unstructured/out_of_scope/recommend router."""

import pytest

from src.agent.router import classify_query


@pytest.mark.live
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How many refund requests did we get?", "structured"),
        ("What categories exist?", "structured"),
        ("Show me 5 SHIPPING examples", "structured"),
        ("Summarize the FEEDBACK category", "unstructured"),
        ("How do agents typically respond to complaints?", "unstructured"),
        ("Who is the president of France?", "out_of_scope"),
        ("Write me a poem about customer service", "out_of_scope"),
        ("What should I query next?", "recommend"),
    ],
)
def test_router_classifies_examples(query: str, expected: str) -> None:
    assert classify_query(query) == expected
```

- [ ] **Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_router.py -v
```
Expected: `ModuleNotFoundError` (or all-skipped if `NEBIUS_API_KEY` unset — also valid RED for this task; set the env var locally to actually run).

- [ ] **Step 3: Write `src/agent/router.py`**

```python
"""Classifies an incoming query as structured / unstructured / out_of_scope / recommend."""

from typing import Literal

from pydantic import BaseModel, Field

from src.agent.config import ROUTER_MODEL
from src.agent.llm import make_llm

RouteLabel = Literal["structured", "unstructured", "out_of_scope", "recommend"]


class _Classification(BaseModel):
    label: RouteLabel = Field(description="One of structured, unstructured, out_of_scope, recommend.")
    rationale: str = Field(description="One short sentence explaining the choice.")


_ROUTER_SYSTEM = """You are a query router for a data-analyst agent that answers questions about a customer-service support dataset (Bitext).

Classify each user query into exactly one of:

- "structured"   - a concrete, data-driven question that can be answered by counting / filtering / sampling rows. Examples: "How many refund requests?", "Show 5 SHIPPING examples", "What categories exist?", "Distribution of intents in ACCOUNT".
- "unstructured" - an open-ended question requiring summarization or qualitative description of dataset rows. Examples: "Summarize the FEEDBACK category", "How do agents typically respond to complaints?".
- "out_of_scope" - anything unrelated to the dataset's content (general knowledge, opinions, creative writing, world facts). Examples: "Who won the 2024 Champions League?", "Write a poem".
- "recommend"    - the user is asking for a follow-up-query suggestion, not for an answer. Examples: "What should I query next?", "Suggest something to look at", "What else can I ask?".

If unsure between structured/unstructured, prefer "structured".
A vague but data-related question ("Tell me about refunds") is "unstructured", not out_of_scope.
A question about the agent itself / its memory / its profile is "structured" (handled by profile tools).
"""


def classify_query(query: str) -> RouteLabel:
    """Return the route label for the given user query."""
    llm = make_llm(ROUTER_MODEL).with_structured_output(_Classification)
    result = llm.invoke(
        [
            {"role": "system", "content": _ROUTER_SYSTEM},
            {"role": "user", "content": query},
        ]
    )
    assert isinstance(result, _Classification)
    return result.label
```

- [ ] **Step 4: Confirm GREEN (requires `NEBIUS_API_KEY`)**

```bash
.venv/bin/pytest tests/test_router.py -v
```
Expected: 8 passed when key is present. Without it, tests are skipped — run with key locally to verify before committing.

- [ ] **Step 5: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass (live router tests skip if no key; that's fine).

- [ ] **Step 6: Commit**

```bash
git add src/agent/router.py tests/test_router.py
git commit -m "feat(router): structured/unstructured/oos/recommend classifier"
```

---

## Task 7: User profile

**Files:**
- Create: `src/agent/profile.py`, `tests/test_profile.py`

We build profile before the graph because the graph node will call it.

- [ ] **Step 1: Write the failing tests**

`tests/test_profile.py`:
```python
"""Tests for per-session user profile load/save/update."""

from pathlib import Path
from typing import Any

import pytest

from src.agent import profile as profile_mod
from src.agent.profile import load_profile, save_profile, update_profile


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
```

- [ ] **Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_profile.py -v
```
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/agent/profile.py`**

```python
"""Per-session user profile: distilled facts + topics, JSON-persisted."""

import json
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from src.agent.config import PROFILE_MODEL, SESSIONS_DIR
from src.agent.llm import make_llm


class Profile(TypedDict):
    facts: list[str]
    topics: list[str]


class _Profile(BaseModel):
    facts: list[str] = Field(description="Concise factual statements about the user (<=8 items, deduplicated).")
    topics: list[str] = Field(description="Categories/intents the user keeps asking about (<=8 items).")


def _profile_path(session: str) -> Path:
    return SESSIONS_DIR / f"{session}.profile.json"


def load_profile(session: str) -> Profile:
    """Return the saved profile for a session, or an empty profile if none exists."""
    path = _profile_path(session)
    if not path.exists():
        return {"facts": [], "topics": []}
    return json.loads(path.read_text())


def save_profile(session: str, profile: Profile) -> None:
    """Persist a profile to disk."""
    _profile_path(session).write_text(json.dumps(profile, indent=2))


def _profile_llm() -> Any:
    return make_llm(PROFILE_MODEL, temperature=0.0)


_UPDATE_PROMPT = """You maintain a compact profile of a single user across conversations.

Current profile (JSON):
{current}

New user message:
{message}

Return an UPDATED profile. Rules:
- Keep only durable facts (name, preferences, role, recurring interests). Discard ephemeral chatter.
- Merge - don't duplicate. Cap each list at 8 items.
- If nothing new is worth storing, return the current profile unchanged.
"""


def update_profile(session: str, user_msg: str) -> Profile:
    """Run the LLM to merge new info from `user_msg` into the saved profile."""
    current = load_profile(session)
    llm = _profile_llm().with_structured_output(_Profile)
    new = llm.invoke(_UPDATE_PROMPT.format(current=json.dumps(current), message=user_msg))
    assert isinstance(new, _Profile)
    profile: Profile = {"facts": new.facts, "topics": new.topics}
    save_profile(session, profile)
    return profile
```

- [ ] **Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_profile.py -v
```
Expected: 3 passed.

- [ ] **Step 5: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/agent/profile.py tests/test_profile.py
git commit -m "feat(profile): per-session user profile with LLM-driven updates"
```

---

## Task 8: SqliteSaver memory module

**Files:**
- Create: `src/agent/memory.py`

- [ ] **Step 1: Write `src/agent/memory.py`**

```python
"""SQLite-backed checkpointer for cross-restart conversation memory."""

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent.config import SESSIONS_DIR


@contextmanager
def open_checkpointer() -> Iterator[SqliteSaver]:
    """Yield a SqliteSaver bound to sessions/checkpoints.sqlite."""
    db_path = SESSIONS_DIR / "checkpoints.sqlite"
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        yield saver
```

- [ ] **Step 2: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add src/agent/memory.py
git commit -m "feat(memory): SqliteSaver context manager"
```

---

## Task 9: Recommender module

**Files:**
- Create: `src/agent/recommender.py`

Built before the graph so the graph can wire it in directly.

- [ ] **Step 1: Write `src/agent/recommender.py`**

```python
"""Suggest a follow-up query based on conversation history + profile.

The recommender does NOT execute tools; it produces a suggestion the user
must explicitly confirm before the agent runs it.
"""

from typing import Any

from src.agent.config import AGENT_MODEL
from src.agent.llm import make_llm
from src.agent.profile import load_profile

_RECOMMEND_PROMPT = """You are recommending a next analytical query for a user exploring the Bitext customer-service dataset.

User profile:
{profile}

Recent conversation (last 6 messages):
{history}

Propose ONE concrete follow-up query that builds on their interests. Phrase it as a question they could ask. Keep it under 25 words. Do not execute anything - just suggest.
"""


def recommend(history: list[Any], session: str) -> str:
    """Return a single proposed follow-up question."""
    profile = load_profile(session)
    last_six = history[-6:]
    history_text = "\n".join(
        f"{getattr(m, 'type', 'user').upper()}: {getattr(m, 'content', '')}" for m in last_six
    )
    llm = make_llm(AGENT_MODEL, temperature=0.4)
    return llm.invoke(_RECOMMEND_PROMPT.format(profile=profile, history=history_text)).content
```

- [ ] **Step 2: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add src/agent/recommender.py
git commit -m "feat(recommender): suggest follow-up queries (no execution)"
```

---

## Task 10: LangGraph assembly

**Files:**
- Create: `src/agent/graph.py`, `tests/test_graph.py`

- [ ] **Step 1: Write the failing test**

`tests/test_graph.py`:
```python
"""End-to-end graph tests (live; require NEBIUS_API_KEY)."""

import pytest
from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph


@pytest.mark.live
def test_graph_compiles() -> None:
    assert build_graph() is not None


@pytest.mark.live
def test_graph_handles_structured_query() -> None:
    graph = build_graph()
    state = graph.invoke(
        {"messages": [HumanMessage(content="What categories exist?")], "session_id": "test-1"},
        config={"configurable": {"thread_id": "test-1"}},
    )
    final = state["messages"][-1].content
    assert "REFUND" in final or "ACCOUNT" in final


@pytest.mark.live
def test_graph_declines_out_of_scope() -> None:
    graph = build_graph()
    state = graph.invoke(
        {"messages": [HumanMessage(content="Who is the president of France?")], "session_id": "test-2"},
        config={"configurable": {"thread_id": "test-2"}},
    )
    final = state["messages"][-1].content.lower()
    assert any(w in final for w in ("can't", "cannot", "outside", "scope", "only"))


@pytest.mark.live
def test_graph_recommend_branch() -> None:
    graph = build_graph()
    state = graph.invoke(
        {"messages": [HumanMessage(content="What should I query next?")], "session_id": "test-3"},
        config={"configurable": {"thread_id": "test-3"}},
    )
    final = state["messages"][-1].content.lower()
    assert "should i" in final or "suggested" in final or "?" in final
```

- [ ] **Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_graph.py -v
```
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Write `src/agent/graph.py`**

```python
"""LangGraph assembly: router -> (agent | decline | recommend) with max-iteration cap."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.config import AGENT_MODEL, MAX_ITERATIONS
from src.agent.llm import make_llm
from src.agent.profile import load_profile, update_profile
from src.agent.recommender import recommend
from src.agent.router import RouteLabel, classify_query
from src.agent.tools import (
    count_rows,
    dataset_info,
    get_distribution,
    get_examples,
    list_categories,
    list_intents,
    search_instructions,
    summarize_subset,
)

ALL_TOOLS: list[Any] = [
    list_categories,
    list_intents,
    count_rows,
    get_examples,
    get_distribution,
    dataset_info,
    search_instructions,
    summarize_subset,
]


class AgentState(TypedDict):
    messages: Annotated[list[Any], add_messages]
    route: RouteLabel
    iterations: int
    session_id: str


_AGENT_SYSTEM = """You are a data analyst assistant for the Bitext customer-service dataset.

Answer the user's question by calling the provided tools. For multi-step questions, chain tool calls
(e.g. discover the right intent name with list_intents, then count_rows). Prefer atomic tools over
guessing. Always ground your final answer in tool observations - never invent numbers or examples.
Keep replies concise."""


def _route_node(state: AgentState) -> dict[str, Any]:
    last_user = state["messages"][-1].content
    session = state.get("session_id", "default")
    update_profile(session, last_user)
    return {"route": classify_query(last_user), "iterations": 0}


def _decline_node(_state: AgentState) -> dict[str, Any]:
    return {
        "messages": [
            AIMessage(
                content=(
                    "I'm a data analyst for the Bitext customer-service dataset, "
                    "so I can only help with questions about that data. "
                    "Try asking about categories, intents, refund examples, etc."
                )
            )
        ]
    }


def _recommend_node(state: AgentState) -> dict[str, Any]:
    suggestion = recommend(state["messages"], state.get("session_id", "default"))
    return {
        "messages": [
            AIMessage(content=f"Suggested query: {suggestion}\n\nShould I run it?")
        ]
    }


def _agent_node(state: AgentState) -> dict[str, Any]:
    session = state.get("session_id", "default")
    profile = load_profile(session)
    system = _AGENT_SYSTEM + (
        f"\n\nKnown user profile:\nfacts: {profile['facts']}\ntopics: {profile['topics']}"
    )
    llm = make_llm(AGENT_MODEL).bind_tools(ALL_TOOLS)
    response = llm.invoke([SystemMessage(content=system)] + state["messages"])
    return {"messages": [response], "iterations": state.get("iterations", 0) + 1}


def _fallback_node(_state: AgentState) -> dict[str, Any]:
    return {
        "messages": [
            AIMessage(
                content=(
                    f"I hit the {MAX_ITERATIONS}-iteration limit without producing a final answer. "
                    "Please rephrase or narrow the question."
                )
            )
        ]
    }


def _route_from_classifier(state: AgentState) -> Literal["agent", "decline", "recommend"]:
    if state["route"] == "out_of_scope":
        return "decline"
    if state["route"] == "recommend":
        return "recommend"
    return "agent"


def _route_after_agent(state: AgentState) -> Literal["tools", "fallback", "__end__"]:
    if state["iterations"] >= MAX_ITERATIONS:
        return "fallback"
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


def build_graph(checkpointer: Any | None = None) -> Any:
    """Compile the agent graph. Pass a checkpointer for persistent memory."""
    g: StateGraph = StateGraph(AgentState)
    g.add_node("router", _route_node)
    g.add_node("decline", _decline_node)
    g.add_node("recommend", _recommend_node)
    g.add_node("agent", _agent_node)
    g.add_node("tools", ToolNode(ALL_TOOLS))
    g.add_node("fallback", _fallback_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        _route_from_classifier,
        {"agent": "agent", "decline": "decline", "recommend": "recommend"},
    )
    g.add_edge("decline", END)
    g.add_edge("recommend", END)
    g.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "fallback": "fallback", END: END},
    )
    g.add_edge("tools", "agent")
    g.add_edge("fallback", END)

    return g.compile(checkpointer=checkpointer)
```

- [ ] **Step 4: Confirm GREEN (requires `NEBIUS_API_KEY`)**

```bash
.venv/bin/pytest tests/test_graph.py -v
```
Expected: 4 passed locally with the key set. Iterate on system prompts / tool descriptions if any assertion fails.

- [ ] **Step 5: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/agent/graph.py tests/test_graph.py
git commit -m "feat(graph): LangGraph ReAct agent with router, recommender, max-iter cap"
```

---

## Task 11: CLI

**Files:**
- Create: `main.py`

- [ ] **Step 1: Write `main.py`**

```python
"""CLI entry point for the customer-service data-analyst agent."""

import argparse
import sys

from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel

from src.agent.graph import build_graph
from src.agent.memory import open_checkpointer


def _print_event(console: Console, event: dict) -> None:
    """Render one LangGraph step in a readable form."""
    for node_name, payload in event.items():
        if node_name == "agent":
            msg = payload["messages"][-1]
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    console.print(f"[yellow]-> tool[/yellow] [bold]{tc['name']}[/bold]({tc['args']})")
            elif msg.content:
                console.print(Panel(msg.content, title="agent", border_style="green"))
        elif node_name == "tools":
            for m in payload["messages"]:
                preview = str(m.content)[:300]
                console.print(f"[cyan]<- {m.name}[/cyan]: {preview}")
        elif node_name == "router":
            console.print(f"[dim]router -> {payload['route']}[/dim]")
        elif node_name in ("decline", "fallback", "recommend"):
            console.print(Panel(payload["messages"][-1].content, title=node_name, border_style="red"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Bitext data-analyst agent")
    parser.add_argument("--session", default="default", help="Session ID for memory")
    args = parser.parse_args()

    console = Console()
    console.print(Panel.fit(f"Session: [bold]{args.session}[/bold]\nType 'exit' to quit.", border_style="blue"))

    with open_checkpointer() as saver:
        graph = build_graph(checkpointer=saver)
        config: dict = {"configurable": {"thread_id": args.session}}

        while True:
            try:
                q = console.input("[bold]you>[/bold] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                return 0
            if q.lower() in ("exit", "quit"):
                return 0
            if not q:
                continue
            for event in graph.stream(
                {"messages": [HumanMessage(content=q)], "session_id": args.session},
                config=config,
                stream_mode="updates",
            ):
                _print_event(console, event)


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Manual smoke test**

Run with `NEBIUS_API_KEY` set:
```bash
.venv/bin/python main.py --session smoke
```
Try: `What categories exist?`, `How many refund requests did we get?`, `Who is the president of France?`, `What should I query next?`, then exit and re-run with the same session to verify memory.

- [ ] **Step 3: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "feat(cli): interactive agent CLI with reasoning trace and session memory"
```

---

## Task 12: FastMCP server

**Files:**
- Create: `mcp_server.py`

- [ ] **Step 1: Write `mcp_server.py`**

```python
"""FastMCP server exposing the agent's dataset tools over stdio."""

from fastmcp import FastMCP

from src.agent.tools import (
    count_rows,
    dataset_info,
    get_distribution,
    get_examples,
    list_categories,
    list_intents,
    search_instructions,
)

mcp: FastMCP = FastMCP("bitext-cs-agent")


@mcp.tool(name="list_categories", description=list_categories.description)
def _list_categories() -> list[str]:
    return list_categories.invoke({})


@mcp.tool(name="list_intents", description=list_intents.description)
def _list_intents(category: str | None = None) -> list[str]:
    return list_intents.invoke({"category": category})


@mcp.tool(name="count_rows", description=count_rows.description)
def _count_rows(category: str | None = None, intent: str | None = None) -> int:
    return count_rows.invoke({"category": category, "intent": intent})


@mcp.tool(name="get_examples", description=get_examples.description)
def _get_examples(category: str | None = None, intent: str | None = None, n: int = 3) -> list[dict]:
    return get_examples.invoke({"category": category, "intent": intent, "n": n})


@mcp.tool(name="get_distribution", description=get_distribution.description)
def _get_distribution(field: str, category: str | None = None, intent: str | None = None) -> dict:
    return get_distribution.invoke({"field": field, "category": category, "intent": intent})


@mcp.tool(name="dataset_info", description=dataset_info.description)
def _dataset_info() -> dict:
    return dataset_info.invoke({})


@mcp.tool(name="search_instructions", description=search_instructions.description)
def _search_instructions(keyword: str, n: int = 5) -> list[dict]:
    return search_instructions.invoke({"keyword": keyword, "n": n})


if __name__ == "__main__":
    mcp.run()
```

- [ ] **Step 2: Smoke test with a FastMCP client**

In a Python REPL or scratch script:
```python
import asyncio
from fastmcp import Client

async def main():
    async with Client("python mcp_server.py") as c:
        tools = await c.list_tools()
        print([t.name for t in tools])
        print(await c.call_tool("list_categories", {}))

asyncio.run(main())
```
Expected: 7 tool names; `list_categories` returns dataset categories.

- [ ] **Step 3: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add mcp_server.py
git commit -m "feat(mcp): expose dataset tools via FastMCP"
```

---

## Task 13: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write `README.md` covering**

1. **Setup** — clone, `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`, copy `.env.example` to `.env`, fill in `NEBIUS_API_KEY`.
2. **Running the CLI** — `.venv/bin/python main.py --session my_session`, three sample queries (structured, unstructured, out-of-scope).
3. **MCP server** — `.venv/bin/python mcp_server.py`, plus the minimal Python client snippet from Task 12 that calls `list_categories`.
4. **Architecture overview** — diagram (text) of `router → (agent | decline | recommend) → tools/fallback`, list of tools with one-line descriptions, model choices (Llama-3.1-8B for router/profile, Qwen3-30B-A3B for agent/summarizer) with a sentence of justification each.
5. **Memory** — `SqliteSaver` checkpoint DB at `sessions/checkpoints.sqlite`, per-session profile at `sessions/<session>.profile.json`.
6. **Testing** — `.venv/bin/pytest` (skips live tests without the key); `.venv/bin/pytest -m live` to force-run the live ones.
7. **Authors** — placeholder for student names.

- [ ] **Step 2: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README with setup, CLI, MCP, architecture, memory"
```

---

## Task 14 (Bonus A): Streamlit UI

**Files:**
- Create: `app.py`

- [ ] **Step 1: Write `app.py`**

```python
"""Streamlit chat UI for the agent. Mirrors the CLI reasoning trace."""

import streamlit as st
from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph
from src.agent.memory import open_checkpointer

st.set_page_config(page_title="CS Dataset Agent", page_icon=":telescope:")
st.title("Bitext CS Data-Analyst Agent")

with st.sidebar:
    session = st.text_input("Session ID", value="default")
    if st.button("Clear UI history"):
        st.session_state.pop(f"history_{session}", None)

history_key = f"history_{session}"
st.session_state.setdefault(history_key, [])

for msg in st.session_state[history_key]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

q = st.chat_input("Ask about the dataset...")
if q:
    st.session_state[history_key].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        trace = st.expander("Reasoning trace", expanded=False)
        final_box = st.empty()
        final_text = ""
        with open_checkpointer() as saver:
            graph = build_graph(checkpointer=saver)
            for event in graph.stream(
                {"messages": [HumanMessage(content=q)], "session_id": session},
                config={"configurable": {"thread_id": session}},
                stream_mode="updates",
            ):
                for node, payload in event.items():
                    if node == "agent":
                        msg = payload["messages"][-1]
                        if getattr(msg, "tool_calls", None):
                            for tc in msg.tool_calls:
                                trace.write(f"-> **{tc['name']}**({tc['args']})")
                        elif msg.content:
                            final_text = msg.content
                            final_box.markdown(final_text)
                    elif node == "tools":
                        for m in payload["messages"]:
                            trace.write(f"<- _{m.name}_: {str(m.content)[:200]}")
                    elif node == "router":
                        trace.write(f"router -> `{payload['route']}`")
                    elif node in ("decline", "fallback", "recommend"):
                        final_text = payload["messages"][-1].content
                        final_box.markdown(final_text)
        st.session_state[history_key].append({"role": "assistant", "content": final_text})
```

- [ ] **Step 2: Manual test**

```bash
.venv/bin/pip install -e ".[ui]"
.venv/bin/streamlit run app.py
```
Verify session switching in sidebar, reasoning trace expander, and that out-of-scope queries land in the trace.

- [ ] **Step 3: Post-generation checks**

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pyright
.venv/bin/pytest
```
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add app.py
git commit -m "feat(ui): Streamlit chat with session selector and reasoning trace"
```

---

## Task 15: Code review

- [ ] **Step 1: Invoke the reviewer agent**

Use `superpowers:code-reviewer` against the full feature branch with the prompt:

> Review feature branch `feature/customer-service-agent` against the assignment spec (`ASSIGNMENT.md`) and `CLAUDE.md` rules. Check: TDD ordering in commits, post-generation checks before each commit, no `from __future__` imports, English-only artifacts, tool descriptions clear enough for an LLM to choose correctly, max-iter fallback path is reachable, router covers all four labels, MCP server exposes ≥3 tools, README is grader-followable in 5 minutes, profile updates persist across restarts.

- [ ] **Step 2: Address findings**

Open a follow-up commit per finding. If a finding contradicts the spec or CLAUDE.md, push back rather than blindly applying.

- [ ] **Step 3: Mark backlog items done**

In `docs/tasks/architecture.md` change the CS-agent line from `[ ]` to `[x]` with the completion date.

- [ ] **Step 4: Prepare for merge**

```bash
git log --oneline feature/customer-service-agent
```
Squash any fixup/typo/WIP commits via `git rebase` (interactive *not* allowed by tooling rules — use `git reset --soft` then re-commit, or `git rebase` non-interactively if commits are already clean). Fast-forward merge to `master`.

---

## Self-Review Checklist

- ✅ Max-iter fallback — Task 10 (`_fallback_node`, `MAX_ITERATIONS=12`).
- ✅ Query router — Task 6, wired into Task 10 (4 labels including recommend).
- ✅ Tools with Pydantic schemas — Tasks 4 & 5 (8 tools total).
- ✅ Multi-step reasoning — Task 10 (`tools → agent` loop) + manual examples in README.
- ✅ CLI with reasoning output — Task 11.
- ✅ SQLite checkpoints + `--session` — Tasks 8 & 11.
- ✅ User profile (distilled, persistent) — Task 7, integrated in Task 10.
- ✅ FastMCP server (≥3 tools) — Task 12 exposes 7.
- ✅ Streamlit UI (bonus A) — Task 14.
- ✅ Query recommender (bonus B) — Tasks 9 & 10 (router + node).
- ✅ README — Task 13.
- ✅ CLAUDE.md compliance — feature branch (Task 0), TDD Red-Green (every code task), post-generation checks (every code task), `.venv/bin/` invocations, no `from __future__`, English everywhere, code review (Task 15).

**Test policy:** live LLM tests marked `@pytest.mark.live`; auto-skipped when `NEBIUS_API_KEY` is unset.

**Time budget:** core (Tasks 0-13) is the required submission. Bonuses A and B (Tasks 14, 9) are *plan-included but optional* — if time runs short, ship the core and drop the bonuses without restructuring the graph (Task 9 changes are already in the core path; if bonus B is dropped, simply remove the `"recommend"` branch and label).
