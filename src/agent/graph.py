"""LangGraph assembly: router -> (agent | decline | recommend) with max-iteration cap."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.config import AGENT_MODEL, MAX_ITERATIONS
from src.agent.llm import make_llm
from src.agent.profile import load_profile, update_profile
from src.agent.recommender import recommend
from src.agent.router import FollowUpLabel, RouteLabel, classify_follow_up, classify_query
from src.agent.tools import (
    count_rows,
    dataset_info,
    get_distribution,
    get_examples,
    get_profile,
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
    get_profile,
]


class AgentState(TypedDict):
    messages: Annotated[list[Any], add_messages]
    route: RouteLabel
    iterations: int
    session_id: str
    pending_suggestion: str | None
    follow_up: FollowUpLabel | None


_AGENT_SYSTEM = """You are a data analyst assistant for the Bitext customer-service dataset.

Answer the user's question by calling the provided tools. For multi-step questions, chain tool calls
(e.g. discover the right intent name with list_intents, then count_rows). Prefer atomic tools over
guessing. Always ground your final answer in tool observations - never invent numbers or examples.
Keep replies concise."""


def _route_node(state: AgentState) -> dict[str, Any]:
    last_user = state["messages"][-1].content
    session = state.get("session_id", "default")
    route = classify_query(last_user)
    if route != "out_of_scope":
        update_profile(session, last_user)
    pending = state.get("pending_suggestion")
    if pending and route != "recommend":
        follow_up = classify_follow_up(last_user, pending)
        return {"route": route, "iterations": 0, "follow_up": follow_up}
    return {"route": route, "iterations": 0, "follow_up": None}


def _decline_node(state: AgentState) -> dict[str, Any]:  # noqa: ARG001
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
        "messages": [AIMessage(content=f"Suggested query: {suggestion}\n\nShould I run it?")],
        "pending_suggestion": suggestion,
    }


def _confirm_node(state: AgentState) -> dict[str, Any]:
    suggestion = state.get("pending_suggestion") or ""
    return {
        "messages": [HumanMessage(content=suggestion)],
        "pending_suggestion": None,
        "follow_up": None,
    }


def _refine_node(state: AgentState) -> dict[str, Any]:
    suggestion = recommend(
        state["messages"], state.get("session_id", "default"), refine_context=state.get("pending_suggestion")
    )
    return {
        "messages": [AIMessage(content=f"Refined suggestion: {suggestion}\n\nShould I run it?")],
        "pending_suggestion": suggestion,
        "follow_up": None,
    }


def _cancel_node(state: AgentState) -> dict[str, Any]:
    return {
        "messages": [AIMessage(content="Understood. The suggestion has been cancelled.")],
        "pending_suggestion": None,
        "follow_up": None,
    }


def _agent_node(state: AgentState) -> dict[str, Any]:
    session = state.get("session_id", "default")
    profile = load_profile(session)
    system = _AGENT_SYSTEM + (f"\n\nKnown user profile:\nfacts: {profile['facts']}\ntopics: {profile['topics']}")
    llm = make_llm(AGENT_MODEL).bind_tools(ALL_TOOLS)
    response = llm.invoke([SystemMessage(content=system)] + state["messages"])
    return {"messages": [response], "iterations": state.get("iterations", 0) + 1}


def _fallback_node(state: AgentState) -> dict[str, Any]:  # noqa: ARG001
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


def _route_from_classifier(
    state: AgentState,
) -> Literal["agent", "decline", "recommend", "confirm", "refine", "cancel"]:
    pending = state.get("pending_suggestion")
    follow_up = state.get("follow_up")
    if pending and follow_up:
        if follow_up == "confirm":
            return "confirm"
        if follow_up == "refine":
            return "refine"
        return "cancel"
    if state["route"] == "out_of_scope":
        return "decline"
    if state["route"] == "recommend":
        return "recommend"
    return "agent"


def _route_after_agent(state: AgentState) -> str:
    if state.get("iterations", 0) >= MAX_ITERATIONS:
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
    g.add_node("confirm", _confirm_node)
    g.add_node("refine", _refine_node)
    g.add_node("cancel", _cancel_node)
    g.add_node("agent", _agent_node)
    g.add_node("tools", ToolNode(ALL_TOOLS))
    g.add_node("fallback", _fallback_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        _route_from_classifier,
        {
            "agent": "agent",
            "decline": "decline",
            "recommend": "recommend",
            "confirm": "confirm",
            "refine": "refine",
            "cancel": "cancel",
        },
    )
    g.add_edge("decline", END)
    g.add_edge("recommend", END)
    g.add_edge("confirm", "agent")
    g.add_edge("refine", END)
    g.add_edge("cancel", END)
    g.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "fallback": "fallback", END: END},
    )
    g.add_edge("tools", "agent")
    g.add_edge("fallback", END)

    return g.compile(checkpointer=checkpointer)
