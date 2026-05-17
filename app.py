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
                        follow_up = payload.get("follow_up")
                        label = f"{payload['route']} (follow-up: {follow_up})" if follow_up else payload["route"]
                        trace.write(f"router -> `{label}`")
                    elif node in ("decline", "fallback"):
                        final_text = payload["messages"][-1].content
                        final_box.markdown(final_text)
                    elif node in ("recommend", "refine"):
                        final_text = payload["messages"][-1].content
                        final_box.markdown(final_text)
                    elif node == "cancel":
                        final_text = payload["messages"][-1].content
                        final_box.markdown(final_text)
        st.session_state[history_key].append({"role": "assistant", "content": final_text})
