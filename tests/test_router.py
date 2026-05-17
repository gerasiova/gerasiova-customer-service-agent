"""Tests for the structured/unstructured/out_of_scope/recommend router."""

import pytest

from src.agent.router import classify_follow_up, classify_query


@pytest.mark.live
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How many refund requests did we get?", "structured"),
        ("What categories exist?", "structured"),
        ("Show me 5 SHIPPING examples", "structured"),
        ("Summarize the FEEDBACK category", "unstructured"),
        ("How do agents typically respond to complaints?", "unstructured"),
        ("Who is the president of France?", "out_of_scope"),
        ("Write me a poem about customer service", "out_of_scope"),
        ("What should I query next?", "recommend"),
    ],
)
def test_router_classifies_examples(query: str, expected: str) -> None:
    assert classify_query(query) == expected


_SUGGESTION = "Show 5 examples from the REFUND category"


@pytest.mark.live
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Yes, do it.", "confirm"),
        ("Sure, go ahead.", "confirm"),
        ("Yes please.", "confirm"),
        ("I'd rather see the distribution instead.", "refine"),
        ("Can you show intents instead?", "refine"),
        ("No thanks.", "cancel"),
        ("Never mind.", "cancel"),
    ],
)
def test_classify_follow_up(reply: str, expected: str) -> None:
    assert classify_follow_up(reply, _SUGGESTION) == expected
