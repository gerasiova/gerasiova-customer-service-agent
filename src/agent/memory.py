"""SQLite-backed checkpointer for cross-restart conversation memory."""

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent.config import SESSIONS_DIR


@contextmanager
def open_checkpointer() -> Iterator[SqliteSaver]:
    """Yield a SqliteSaver bound to sessions/checkpoints.sqlite."""
    db_path = SESSIONS_DIR / "checkpoints.sqlite"
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        yield saver
