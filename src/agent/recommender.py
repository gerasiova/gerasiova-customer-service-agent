"""Suggest a follow-up query based on conversation history + profile.

The recommender does NOT execute tools; it produces a suggestion the user
must explicitly confirm before the agent runs it.
"""

from typing import Any

from src.agent.config import AGENT_MODEL
from src.agent.llm import make_llm
from src.agent.profile import load_profile

_RECOMMEND_PROMPT = """You are recommending a next analytical query for a user exploring
the Bitext customer-service dataset.

User profile:
{profile}

Recent conversation (last 6 messages):
{history}

Propose ONE concrete follow-up query that builds on their interests. Phrase it as
a question they could ask. Keep it under 25 words. Do not execute anything - just
suggest.
"""


def recommend(history: list[Any], session: str) -> str:
    """Return a single proposed follow-up question."""
    profile = load_profile(session)
    last_six = history[-6:]
    history_text = "\n".join(f"{getattr(m, 'type', 'user').upper()}: {getattr(m, 'content', '')}" for m in last_six)
    llm = make_llm(AGENT_MODEL, temperature=0.4)
    response = llm.invoke(_RECOMMEND_PROMPT.format(profile=profile, history=history_text))
    if isinstance(response, str):
        return response
    return str(response.content) if hasattr(response, "content") else str(response)
