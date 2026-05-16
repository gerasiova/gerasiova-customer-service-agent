"""FastMCP server exposing the agent's dataset tools over stdio.

Note: `summarize_subset` is intentionally excluded from the MCP server.
It makes a nested LLM call internally, which is undesirable in an MCP server
context where the calling client (an LLM) should orchestrate LLM usage itself
rather than triggering recursive or hidden model invocations server-side.
"""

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
