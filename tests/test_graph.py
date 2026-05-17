"""End-to-end graph tests (live; require NEBIUS_API_KEY)."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from src.agent.graph import AgentState, _route_after_agent, _route_node, build_graph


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


@pytest.mark.live
def test_recommender_executes_after_confirmation() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    # Step 1: ask for recommendation
    state = graph.invoke(
        {"messages": [HumanMessage(content="What should I query next?")], "session_id": "test-rec"},
        config={"configurable": {"thread_id": "test-rec"}},
    )
    assert state.get("pending_suggestion"), "pending_suggestion must be set after recommend"

    # Step 2: confirm
    state = graph.invoke(
        {"messages": [HumanMessage(content="Yes, do it.")], "session_id": "test-rec"},
        config={"configurable": {"thread_id": "test-rec"}},
    )
    tool_call_names = [
        tc["name"] for msg in state["messages"] if getattr(msg, "tool_calls", None) for tc in msg.tool_calls
    ]
    assert tool_call_names, "Agent must call tools after confirmation"
    assert state.get("pending_suggestion") is None, "pending_suggestion must be cleared after execution"


@pytest.mark.live
def test_recommender_refines_suggestion() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    # Step 1: ask for recommendation
    state = graph.invoke(
        {"messages": [HumanMessage(content="What should I query next?")], "session_id": "test-refine"},
        config={"configurable": {"thread_id": "test-refine"}},
    )
    first_suggestion = state.get("pending_suggestion")
    assert first_suggestion, "pending_suggestion must be set after recommend"

    # Step 2: refine
    state = graph.invoke(
        {"messages": [HumanMessage(content="I'd rather see examples instead.")], "session_id": "test-refine"},
        config={"configurable": {"thread_id": "test-refine"}},
    )
    assert state.get("pending_suggestion"), "pending_suggestion must still be set after refine"


def test_fallback_triggered_when_max_iterations_reached() -> None:
    from src.agent.config import MAX_ITERATIONS

    msg = AIMessage(
        content="thinking...",
        tool_calls=[{"name": "list_categories", "args": {}, "id": "1", "type": "tool_call"}],
    )
    state: AgentState = {
        "messages": [msg],
        "route": "structured",
        "iterations": MAX_ITERATIONS,
        "session_id": "test",
        "pending_suggestion": None,
        "follow_up": None,
    }
    result = _route_after_agent(state)
    assert result == "fallback"


def test_tools_triggered_when_tool_calls_present() -> None:
    msg = AIMessage(content="", tool_calls=[{"name": "list_categories", "args": {}, "id": "1", "type": "tool_call"}])
    state: AgentState = {
        "messages": [msg],
        "route": "structured",
        "iterations": 1,
        "session_id": "test",
        "pending_suggestion": None,
        "follow_up": None,
    }
    result = _route_after_agent(state)
    assert result == "tools"


def _make_state(content: str) -> AgentState:
    return {
        "messages": [HumanMessage(content=content)],
        "route": "structured",
        "iterations": 0,
        "session_id": "test",
        "pending_suggestion": None,
        "follow_up": None,
    }


def test_route_node_skips_profile_update_for_out_of_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import graph as graph_mod

    calls: list[str] = []
    monkeypatch.setattr(graph_mod, "classify_query", lambda _: "out_of_scope")
    monkeypatch.setattr(graph_mod, "update_profile", lambda session, msg: calls.append(msg))

    _route_node(_make_state("What do pandas eat?"))

    assert calls == [], "update_profile must not be called for out_of_scope queries"


def test_route_node_updates_profile_for_in_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agent import graph as graph_mod

    calls: list[str] = []
    monkeypatch.setattr(graph_mod, "classify_query", lambda _: "structured")
    monkeypatch.setattr(graph_mod, "update_profile", lambda session, msg: calls.append(msg))

    _route_node(_make_state("How many refund requests?"))

    assert len(calls) == 1, "update_profile must be called for in-scope queries"
