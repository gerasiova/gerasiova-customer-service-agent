# Codebase Reference

Agent codename: **cs-agent** — a LangGraph ReAct agent that answers structured, unstructured, and
out-of-scope questions about the Bitext customer-service dataset.

---

## File map

```
src/agent/
├── config.py       — constants: paths, model names, env vars
├── data.py         — dataset load + in-process cache
├── llm.py          — LLM client factory (Nebius / OpenAI-compatible)
├── tools.py        — 8 @tool functions with Pydantic schemas
├── router.py       — classify_query → RouteLabel
├── profile.py      — per-session user profile (JSON on disk)
├── memory.py       — SqliteSaver context manager
├── recommender.py  — suggest follow-up query (no execution)
└── graph.py        — LangGraph assembly + build_graph()

main.py             — CLI entry point  (--session)
mcp_server.py       — FastMCP server   (7 tools over stdio)
app.py              — Streamlit chat UI (bonus)

tests/
├── conftest.py         — live-test skip hook
├── test_data.py        — dataset loading
├── test_tools.py       — all 8 tools
├── test_router.py      — @pytest.mark.live (requires NEBIUS_API_KEY)
├── test_profile.py     — load/save/update with FakeLLM
├── test_memory.py      — open_checkpointer yields SqliteSaver
├── test_recommender.py — recommend() with mocked make_llm
├── test_llm.py         — RuntimeError when key missing
└── test_graph.py       — offline fallback tests + live E2E
```

---

## Dataset

Source: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (HuggingFace).  
Cached on disk at `data/` after first download.

| field       | description                                          |
|-------------|------------------------------------------------------|
| instruction | User message (synthetic, intentional typos/variants) |
| category    | Top-level grouping — 11 values (REFUND, ORDER, …)   |
| intent      | Fine-grained intent — 27 values total               |
| response    | Agent reply                                          |
| flags       | Style tags (B=basic, L=long, Q=question, Z=colloquial) |

**26 872 rows.** Categories: ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER,
PAYMENT, REFUND, SHIPPING, SUBSCRIPTION.

---

## Module details

### `config.py`

Constants loaded once at import time. `.env` is read via `python-dotenv`.

```python
PROJECT_ROOT  # Path to assignment1.3/
DATA_DIR      # PROJECT_ROOT / "data"       — dataset cache
SESSIONS_DIR  # PROJECT_ROOT / "sessions"   — SQLite DB + profile JSONs

NEBIUS_API_KEY   # str, from env
NEBIUS_BASE_URL  # str, default https://api.studio.nebius.com/v1/

ROUTER_MODEL  = "meta-llama/Meta-Llama-3.1-8B-Instruct"   # router + profile
AGENT_MODEL   = "Qwen/Qwen3-30B-A3B-Instruct-2507"         # agent + summarizer
PROFILE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"

MAX_ITERATIONS = 12   # fallback after this many agent steps
```

---

### `data.py`

```python
load_dataset() -> pd.DataFrame   # downloads dataset, uses DATA_DIR as cache
get_dataframe() -> pd.DataFrame  # @lru_cache singleton — same object every call
```

First call to `get_dataframe()` triggers a HuggingFace download (~5 MB).
Subsequent calls in the same process return the cached DataFrame instantly.

---

### `llm.py`

```python
make_llm(model: str, temperature: float = 0.0, **kwargs) -> ChatOpenAI
```

Builds a `langchain_openai.ChatOpenAI` pointed at Nebius.
Raises `RuntimeError("NEBIUS_API_KEY is not set")` if the key is empty.

Usage:
```python
from src.agent.llm import make_llm
from src.agent.config import AGENT_MODEL

llm = make_llm(AGENT_MODEL, temperature=0.2)
response = llm.invoke("Hello")
print(response.content)
```

---

### `tools.py`

Eight LangChain `@tool` functions. Each is callable two ways:

```python
# As a LangChain tool (used by the agent graph):
list_categories.invoke({})

# As a plain function (for direct use or testing):
# Not recommended — invoke() handles schema validation.
```

#### Tool catalogue

| tool | args | returns | when to use |
|------|------|---------|-------------|
| `list_categories` | — | `list[str]` | "What categories exist?" |
| `list_intents` | `category?` | `list[str]` | "What intents are in REFUND?" |
| `count_rows` | `category?`, `intent?` | `int` | "How many X?" |
| `get_examples` | `category?`, `intent?`, `n=3` | `list[dict]` | "Show me 5 examples of X" |
| `get_distribution` | `field`, `category?`, `intent?` | `dict[str,int]` | "Distribution of intents in ACCOUNT" |
| `dataset_info` | — | `dict` | "What does the dataset look like?" |
| `search_instructions` | `keyword`, `n=5` | `list[dict]` | "People wanting money back" (free-text) |
| `summarize_subset` | `category?`, `intent?`, `sample_size=20`, `focus="both"` | `str` | "Summarize the FEEDBACK category" (calls LLM) |

**Filters are case-insensitive.** `category="refund"` and `category="REFUND"` both work.

`get_examples` returns dicts with keys: `instruction`, `response`, `category`, `intent`.  
`search_instructions` returns dicts with keys: `instruction`, `category`, `intent`.  
`get_distribution` returns `{value: count}` sorted by count descending.  
`summarize_subset` makes a real LLM call — it will fail if `NEBIUS_API_KEY` is unset.

Example direct calls:
```python
from src.agent.tools import list_categories, count_rows, get_examples, get_distribution

list_categories.invoke({})
# → ['ACCOUNT', 'CANCEL', 'CONTACT', ...]

count_rows.invoke({"category": "REFUND"})
# → 2992

count_rows.invoke({"intent": "get_refund"})
# → 997

get_examples.invoke({"category": "REFUND", "n": 2})
# → [{"instruction": "...", "response": "...", "category": "REFUND", "intent": "get_refund"}, ...]

get_distribution.invoke({"field": "intent", "category": "ACCOUNT"})
# → {"create_account": 847, "edit_account": 839, ...}
```

---

### `router.py`

```python
RouteLabel = Literal["structured", "unstructured", "out_of_scope", "recommend"]

classify_query(query: str) -> RouteLabel
```

Single LLM call (`ROUTER_MODEL`, structured output). Returns one of four labels:

| label | meaning |
|-------|---------|
| `structured` | Concrete data question — count, filter, sample |
| `unstructured` | Open-ended — summarize, describe, explain |
| `out_of_scope` | Not about the dataset (world facts, creative writing) |
| `recommend` | User asks for a suggested next query |

Usage:
```python
from src.agent.router import classify_query
classify_query("How many refund requests?")  # → "structured"
classify_query("Who is the president of France?")  # → "out_of_scope"
```

Requires `NEBIUS_API_KEY`.

---

### `profile.py`

Per-session user profile stored at `sessions/<session>.profile.json`.
Structure: `{"facts": [...], "topics": [...]}` — max 8 items each.

```python
load_profile(session: str) -> Profile          # returns empty profile if file absent
save_profile(session: str, profile: Profile)   # writes JSON to disk
update_profile(session: str, user_msg: str) -> Profile  # LLM merges new info
```

`update_profile` makes a real LLM call (`PROFILE_MODEL`) to extract durable facts from
the user's message and merge them into the existing profile. It calls `save_profile`
internally — the updated profile is immediately persisted.

Usage:
```python
from src.agent.profile import load_profile, update_profile

profile = load_profile("alice")
# → {"facts": [], "topics": []}

update_profile("alice", "My name is Alice, I'm interested in refunds.")
load_profile("alice")
# → {"facts": ["calls themselves Alice"], "topics": ["REFUND"]}
```

---

### `memory.py`

```python
open_checkpointer() -> Iterator[SqliteSaver]   # context manager
```

Yields a `SqliteSaver` bound to `sessions/checkpoints.sqlite`.
Pass it to `build_graph(checkpointer=...)` to enable cross-restart conversation memory.

Usage:
```python
from src.agent.memory import open_checkpointer
from src.agent.graph import build_graph

with open_checkpointer() as saver:
    graph = build_graph(checkpointer=saver)
    # graph.invoke(...)
```

---

### `recommender.py`

```python
recommend(history: list[Any], session: str) -> str
```

Uses the last 6 messages from `history` + the session profile to generate a single
follow-up query suggestion. Makes a real LLM call (`AGENT_MODEL`, temperature 0.4).
Does **not** execute any tools — returns a plain string suggestion.

---

### `graph.py`

```python
build_graph(checkpointer: Any | None = None) -> CompiledStateGraph
```

Assembles and compiles the full LangGraph. Pass a `SqliteSaver` for persistent memory.

**Nodes:**

| node | what it does |
|------|-------------|
| `router` | Calls `update_profile` + `classify_query`; sets `route` and resets `iterations=0` |
| `agent` | Calls LLM with tools bound; increments `iterations` |
| `tools` | LangGraph `ToolNode` — executes whichever tool the agent called |
| `decline` | Returns a polite refusal (out-of-scope path) |
| `recommend` | Calls `recommend()` and returns suggestion |
| `fallback` | Returns graceful message when `iterations >= MAX_ITERATIONS` |

**Graph flow:**
```
START → router → [structured/unstructured] → agent ⟷ tools
                 [out_of_scope]            → decline → END
                 [recommend]               → recommend → END
        agent → fallback → END  (if iterations >= 12)
        agent → END             (if no tool calls in response)
```

**State shape (`AgentState`):**
```python
{
    "messages":   list[BaseMessage],  # accumulated via add_messages reducer
    "route":      RouteLabel,         # set by router node
    "iterations": int,                # incremented by agent node
    "session_id": str,                # passed in by caller
}
```

Usage (no persistence):
```python
from src.agent.graph import build_graph
from langchain_core.messages import HumanMessage

graph = build_graph()
result = graph.invoke(
    {"messages": [HumanMessage(content="What categories exist?")], "session_id": "test"},
    config={"configurable": {"thread_id": "test"}},
)
print(result["messages"][-1].content)
```

Usage (with persistence):
```python
from src.agent.memory import open_checkpointer

with open_checkpointer() as saver:
    graph = build_graph(checkpointer=saver)
    result = graph.invoke(
        {"messages": [HumanMessage(content="Show me 3 refund examples")], "session_id": "alice"},
        config={"configurable": {"thread_id": "alice"}},
    )
```

Streaming (prints each node's output as it arrives):
```python
for event in graph.stream(
    {"messages": [HumanMessage(content="How many complaints?")], "session_id": "alice"},
    config={"configurable": {"thread_id": "alice"}},
    stream_mode="updates",
):
    for node_name, payload in event.items():
        print(node_name, payload)
```

---

## Entry points

### CLI — `main.py`

```bash
.venv/bin/python main.py --session <session_id>
```

Interactive loop. Prints reasoning trace (tool calls + observations) via `rich`.
`--session` defaults to `"default"`. Same session ID restores conversation history.

### MCP server — `mcp_server.py`

```bash
.venv/bin/python mcp_server.py
```

Exposes 7 tools (all except `summarize_subset`) over stdio as FastMCP tools.
Client example:
```python
import asyncio
from fastmcp import Client

async def main():
    async with Client("python mcp_server.py") as c:
        print(await c.call_tool("list_categories", {}))

asyncio.run(main())
```

### Streamlit UI — `app.py`

```bash
.venv/bin/pip install -e ".[ui]"
.venv/bin/streamlit run app.py
```

Chat interface with session selector in sidebar and collapsible reasoning trace.

---

## Running tests

```bash
.venv/bin/pytest                  # offline only (skips live tests)
.venv/bin/pytest -m live          # live tests (requires NEBIUS_API_KEY in .env)
.venv/bin/pytest -m "not live"    # explicit offline-only
.venv/bin/pytest tests/test_tools.py -v   # single file
```

Live tests: `test_router.py` (8 tests), `test_graph.py` (4 tests).
Offline suite: 22 tests.
