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
            route = payload.get("route", "?")
            follow_up = payload.get("follow_up")
            label = f"{route} (follow-up: {follow_up})" if follow_up else route
            console.print(f"[dim]router -> {label}[/dim]")
        elif node_name in ("decline", "fallback"):
            console.print(Panel(payload["messages"][-1].content, title=node_name, border_style="red"))
        elif node_name in ("recommend", "refine"):
            console.print(Panel(payload["messages"][-1].content, title=node_name, border_style="yellow"))
        elif node_name == "cancel":
            console.print(Panel(payload["messages"][-1].content, title="cancel", border_style="dim"))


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
