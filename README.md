# Customer-Service Data-Analyst Agent

A LangGraph-powered agent that answers structured and unstructured questions about the
[Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
dataset (26 872 rows, 11 categories, 27 intents).

---

## 1. Setup

```bash
git clone <repo>
cd assignment1.3
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
# Open .env and set NEBIUS_API_KEY=<your key>
```

The `.env.example` also exposes `NEBIUS_BASE_URL` (defaults to `https://api.studio.nebius.com/v1/`).

---

## 2. Running the CLI

```bash
.venv/bin/python main.py --session my_session
```

`--session` identifies the conversation thread. Re-using the same ID resumes the session
from the last message (persistent SQLite checkpoint).

### Sample queries

| Type | Example |
|------|---------|
| Structured | `How many rows have intent "cancel_order"?` |
| Unstructured | `Summarize how agents typically handle refund requests.` |
| Out-of-scope | `What is the capital of France?` |

---

## 3. MCP Server

The same dataset tools are available as an MCP server over stdio.
The client launches the server automatically as a subprocess — no need to start it separately.

**Connect a client and call a tool:**

```bash
.venv/bin/python mcp_client_example.py
```

Expected output:
```
Available tools: ['list_categories', 'list_intents', 'count_rows', ...]
Categories: ['ACCOUNT', 'CANCEL', 'CONTACT', ...]
```

The client code (`mcp_client_example.py`):

```python
import asyncio
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

async def main() -> None:
    async with Client(PythonStdioTransport("mcp_server.py")) as c:
        tools = await c.list_tools()
        print("Available tools:", [t.name for t in tools])
        result = await c.call_tool("list_categories", {})
        print("Categories:", result.data)

asyncio.run(main())
```

---

## 4. Architecture

```
user input
    │
    ▼
 router ──────────────────────────────────────────────────────┐
    │                                                          │
    ├─ "structured" / "unstructured" ──► agent ◄──► tools     │
    │                                     │                    │
    │                                     └─ fallback          │
    ├─ "out_of_scope" ──► decline                              │
    ├─ "recommend"   ──► recommend (sets pending_suggestion)   │
    │                         │                                │
    │              user reply ▼                                │
    │              ┌─ "confirm" ──► agent (executes)           │
    │              ├─ "refine"  ──► refine (new suggestion)    │
    │              └─ "cancel"  ──► cancel                     │
    └──────────────────────────────────────────────────────────► END
```

### Tools (9 total)

| Tool | Description |
|------|-------------|
| `list_categories` | Return the sorted list of unique top-level categories (e.g. REFUND, ACCOUNT). |
| `list_intents` | Return the sorted list of unique intents, optionally filtered to one category. |
| `count_rows` | Count rows matching optional category/intent filters; no filters returns total. |
| `get_examples` | Sample up to N example rows (instruction + response + labels) with optional filters. |
| `get_distribution` | Return a `{value: count}` mapping for a given column (e.g. distribution by intent). |
| `dataset_info` | Return high-level metadata: total rows, columns, number of categories/intents. |
| `search_instructions` | Case-insensitive substring search over instruction text; returns matching rows. |
| `summarize_subset` | LLM-generated natural-language summary of a sampled subset (user instructions + agent responses). |
| `get_profile` | Return the distilled user profile for the current session (facts and topics of interest). |

### Model choices

| Role | Model | Rationale |
|------|-------|-----------|
| Router + profile updater | `meta-llama/Llama-3.1-8B-Instruct` | Fast and cheap; intent classification and short-text extraction fit well within 8B capabilities. |
| Agent + summarizer | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Strong tool-use and summarization quality; Mixture-of-Experts architecture delivers good performance at reasonable cost. |

---

## 5. Memory

### Conversation memory

`SqliteSaver` checkpoints are stored at `sessions/checkpoints.sqlite`, keyed by the
`--session` argument. The graph state (full message history) survives process restarts.

### User profile

A lightweight JSON file at `sessions/<session>.profile.json` accumulates distilled facts
and topics from each in-scope turn. An LLM node (`meta-llama/Llama-3.1-8B-Instruct`) updates it
after each structured or unstructured query (out-of-scope messages are not recorded).
The agent exposes this via the `get_profile` tool, so "What do you remember about me?" queries
call the tool explicitly rather than relying on the injected system-prompt context.

---

## 6. Known Limitations

**Numeric answers in long sessions.** When a number (e.g. the REFUND count) has already appeared in the conversation from a prior tool call, the LLM may reuse it for follow-up questions instead of querying the dataset again. For a static dataset this is usually harmless; for a live database it could return stale values. Acceptable for this MVP.

---

## 7. Testing

```bash
# Offline tests only (no API key required)
.venv/bin/pytest

# Include live API tests (requires NEBIUS_API_KEY in .env)
.venv/bin/pytest -m live
```

---

## 8. Bonus A — Streamlit UI

```bash
.venv/bin/pip install -e ".[ui]"
.venv/bin/streamlit run app.py
```

- Session ID selector in the sidebar — switch or create sessions without restarting.
- Each agent turn shows the full reasoning trace (tool calls and tool results) inside an
  expandable section below the final answer.

---

## 9. Bonus B — Query Recommender

When the user asks *"What should I query next?"* the agent suggests a relevant follow-up
query based on conversation history and user profile, then enters a multi-turn refinement
loop before executing anything.

```
you> What should I query next?
agent> Suggested query: Show 5 REFUND examples. Should I run it?

you> I'd rather see the distribution instead.
agent> Refined suggestion: What is the distribution of intents in REFUND? Should I run it?

you> Yes, do it.
agent> [calls get_distribution and displays results]
```

Replies are classified as **confirm** / **refine** / **cancel** before the suggested query
is executed. The pending suggestion is tracked in graph state and cleared once confirmed or
cancelled.

---

## 10. Authors

[Student 1 Name] [Student 2 Name]
