"""Per-session user profile: distilled facts + topics, JSON-persisted."""

import json
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from src.agent.config import PROFILE_MODEL, SESSIONS_DIR
from src.agent.llm import make_llm


class Profile(TypedDict):
    facts: list[str]
    topics: list[str]


class _Profile(BaseModel):
    facts: list[str] = Field(description="Concise factual statements about the user (<=8 items, deduplicated).")
    topics: list[str] = Field(description="Categories/intents the user keeps asking about (<=8 items).")


def _profile_path(session: str) -> Path:
    return SESSIONS_DIR / f"{session}.profile.json"


def load_profile(session: str) -> Profile:
    """Return the saved profile for a session, or an empty profile if none exists."""
    path = _profile_path(session)
    if not path.exists():
        return {"facts": [], "topics": []}
    return json.loads(path.read_text())


def save_profile(session: str, profile: Profile) -> None:
    """Persist a profile to disk."""
    _profile_path(session).write_text(json.dumps(profile, indent=2))


def _profile_llm() -> Any:
    return make_llm(PROFILE_MODEL, temperature=0.0)


_UPDATE_PROMPT = """You maintain a compact profile of a single user across conversations.

Current profile (JSON):
{current}

New user message:
{message}

Return an UPDATED profile. Rules:
- Keep only durable facts (name, preferences, role, recurring interests). Discard ephemeral chatter.
- Merge - don't duplicate. Cap each list at 8 items.
- If nothing new is worth storing, return the current profile unchanged.
"""


def update_profile(session: str, user_msg: str) -> Profile:
    """Run the LLM to merge new info from `user_msg` into the saved profile."""
    current = load_profile(session)
    llm = _profile_llm().with_structured_output(_Profile)
    new = llm.invoke(_UPDATE_PROMPT.format(current=json.dumps(current), message=user_msg))
    assert isinstance(new, _Profile)
    profile: Profile = {"facts": new.facts, "topics": new.topics}
    save_profile(session, profile)
    return profile
