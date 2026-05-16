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
