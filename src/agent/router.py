"""Classifies an incoming query as structured / unstructured / out_of_scope / recommend."""

from typing import Literal

from pydantic import BaseModel, Field

from src.agent.config import ROUTER_MODEL
from src.agent.llm import make_llm

RouteLabel = Literal["structured", "unstructured", "out_of_scope", "recommend"]
FollowUpLabel = Literal["confirm", "refine", "cancel"]


class _Classification(BaseModel):
    label: RouteLabel = Field(description="One of structured, unstructured, out_of_scope, recommend.")
    rationale: str = Field(description="One short sentence explaining the choice.")


_ROUTER_SYSTEM = (
    "You are a query router for a data-analyst agent that answers questions about"
    " a customer-service support dataset (Bitext).\n\n"
    "Classify each user query into exactly one of:\n\n"
    '- "structured"   - a concrete, data-driven question answerable by counting / filtering /'
    " sampling rows."
    ' Examples: "How many refund requests?", "Show 5 SHIPPING examples",'
    ' "What categories exist?", "Distribution of intents in ACCOUNT".\n'
    '- "unstructured" - an open-ended question requiring summarization or qualitative'
    " description of dataset rows."
    ' Examples: "Summarize the FEEDBACK category",'
    ' "How do agents typically respond to complaints?".\n'
    '- "out_of_scope" - anything unrelated to the dataset\'s content'
    " (general knowledge, opinions, creative writing, world facts)."
    ' Examples: "Who won the 2024 Champions League?", "Write a poem".\n'
    '- "recommend"    - the user asks for a follow-up-query suggestion, not an answer.'
    ' Examples: "What should I query next?", "Suggest something to look at",'
    ' "What else can I ask?".\n\n'
    'If unsure between structured/unstructured, prefer "structured".\n'
    'A vague but data-related question ("Tell me about refunds") is "unstructured",'
    " not out_of_scope.\n"
    "A question about the agent itself / its memory / its profile is"
    ' "structured" (handled by profile tools).'
    ' Examples: "What do you know about me?", "What do you remember about me?",'
    ' "What is my profile?", "Do you remember my name?".\n'
)


class _FollowUp(BaseModel):
    label: FollowUpLabel = Field(description="One of confirm, refine, cancel.")
    rationale: str = Field(description="One short sentence explaining the choice.")


_FOLLOW_UP_SYSTEM = (
    "The user was shown a suggested query and must respond to it.\n\n"
    "Classify their reply as exactly one of:\n"
    '- "confirm"  — they agree and want the suggestion executed as-is.\n'
    '  Examples: "Yes", "Do it", "Go ahead", "Sure", "Yes please".\n'
    '- "refine"   — they want a different or modified suggestion.\n'
    '  Examples: "I\'d rather see X", "Can you suggest something about Y instead".\n'
    '- "cancel"   — they want to drop the suggestion entirely.\n'
    '  Examples: "No thanks", "Never mind", "Forget it".\n\n"'
    "When in doubt between confirm and refine, prefer refine."
)


def classify_follow_up(user_msg: str, pending_suggestion: str) -> FollowUpLabel:
    """Classify a user reply to a pending query suggestion."""
    llm = make_llm(ROUTER_MODEL).with_structured_output(_FollowUp)
    result = llm.invoke(
        [
            {"role": "system", "content": _FOLLOW_UP_SYSTEM},
            {"role": "user", "content": f'Suggested query: "{pending_suggestion}"\nUser reply: "{user_msg}"'},
        ]
    )
    assert isinstance(result, _FollowUp)
    return result.label


def classify_query(query: str) -> RouteLabel:
    """Return the route label for the given user query."""
    llm = make_llm(ROUTER_MODEL).with_structured_output(_Classification)
    result = llm.invoke(
        [
            {"role": "system", "content": _ROUTER_SYSTEM},
            {"role": "user", "content": query},
        ]
    )
    assert isinstance(result, _Classification)
    return result.label
