"""Request-local admission for RPG answers without exposing HTTP credentials to tools."""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar

# The host supplies a check, never a blanket grant for a session or an RPC batch.
rpg_answer_guard: ContextVar[Callable[[str | None], Awaitable[None]] | None] = ContextVar(
    "mcp_rpg_answer_guard", default=None
)
