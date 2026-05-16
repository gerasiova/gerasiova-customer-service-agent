"""Factory for Nebius Token Factory clients (OpenAI-compatible)."""

from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from src.agent.config import NEBIUS_API_KEY, NEBIUS_BASE_URL


def make_llm(model: str, temperature: float = 0.0, **kwargs: Any) -> ChatOpenAI:
    """Build a ChatOpenAI client pointing at Nebius Token Factory.

    Nebius exposes an OpenAI-compatible API, so ChatOpenAI works directly.
    """
    if not NEBIUS_API_KEY:
        raise RuntimeError("NEBIUS_API_KEY is not set (see .env.example)")
    return ChatOpenAI(
        model=model,
        api_key=SecretStr(NEBIUS_API_KEY),
        base_url=NEBIUS_BASE_URL,
        temperature=temperature,
        **kwargs,
    )
