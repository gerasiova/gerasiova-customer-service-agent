"""Suggest a follow-up query based on conversation history + profile.

The recommender does NOT execute tools; it produces a suggestion the user
must explicitly confirm before the agent runs it.
"""

from typing import Any

from src.agent.config import AGENT_MODEL
from src.agent.llm import make_llm
from src.agent.profile import load_profile

_RECOMMEND_PROMPT = """You are recommending a next analytical query for a user exploring
the Bitext customer-service dataset (categories, intents, example rows, distributions).

User profile:
{profile}

Recent on-topic conversation (last 6 messages):
{history}

Propose ONE concrete follow-up query strictly about the Bitext customer-service dataset.
Do NOT suggest anything unrelated to the dataset (no general knowledge, no other topics).
Phrase it as a question they could ask. Keep it under 25 words. Do not execute anything - just
suggest.
"""

_REFINE_PROMPT = """You are refining a suggested query for a user exploring the Bitext
customer-service dataset.

Original suggestion: {original}

User feedback: {feedback}

Produce ONE revised query that keeps the same topic as the original suggestion but
incorporates the user's feedback. Phrase it as a question they could ask.
Keep it under 25 words. Do not execute anything - just suggest.
"""

_DECLINE_MARKER = "I'm a data analyst for the Bitext"


def recommend(history: list[Any], session: str, refine_context: str | None = None) -> str:
    """Return a single proposed follow-up question.

    Pass refine_context (the original pending suggestion) to reformulate it based on
    the last user message rather than generating a fresh suggestion.
    """
    llm = make_llm(AGENT_MODEL, temperature=0.4)
    if refine_context is not None:
        feedback = str(getattr(history[-1], "content", "")) if history else ""
        prompt = _REFINE_PROMPT.format(original=refine_context, feedback=feedback)
    else:
        profile = load_profile(session)
        on_topic = [m for m in history if _DECLINE_MARKER not in str(getattr(m, "content", ""))]
        last_six = on_topic[-6:]
        history_text = "\n".join(f"{getattr(m, 'type', 'user').upper()}: {getattr(m, 'content', '')}" for m in last_six)
        prompt = _RECOMMEND_PROMPT.format(profile=profile, history=history_text)
    response = llm.invoke(prompt)
    if isinstance(response, str):
        return response
    return str(response.content) if hasattr(response, "content") else str(response)
