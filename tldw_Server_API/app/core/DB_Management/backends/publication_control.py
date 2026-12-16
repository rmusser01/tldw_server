"""Domain-independent contract for publication-only driver control fences."""

import sqlite3
from contextlib import AbstractContextManager
from typing import Any, Protocol

from .base import DatabaseError


class PublicationControlError(DatabaseError):
    """A driver control was refused before affecting an admitted generation."""

    def __init__(self) -> None:
        super().__init__("Keyword publication control is not allowed")


def guard_publication_lifecycle(connection: Any = None, state: Any = None) -> None:
    """Refuse before public teardown can detach either live admission reference."""
    for control in (
        getattr(state, "publication_admission", None),
        getattr(connection, "__dict__", {}).get("_publication_control"),
    ):
        if control is not None:
            control.refuse()
            raise PublicationControlError() from None


class PublicationControl(Protocol):
    """One managed generation referenced by its actual driver connection."""

    def allow_control(self, connection: Any, operation: str) -> bool:
        """Refuse public controls without granting private owner authority."""
        ...

    def validate_generation(self, connection: Any) -> bool:
        """Check public identity/execution and poison native transaction loss."""
        ...

    def acquire(self, connection: Any) -> Any:
        """Return only the pinned checkout between active native commands."""
        ...

    def refuse(self) -> None:
        """Attribute refusal and mark preauthorization failure rollback-only."""
        ...

    def authorize_owner(self, connection: Any, operation: str, decision: int = sqlite3.SQLITE_OK) -> bool:
        """Atomically check and record final authorization with prior policy."""
        ...

    def owner_control(self, connection: Any, operation: str) -> AbstractContextManager[None]:
        """Fence one private native owner operation on this record."""
        ...

    @property
    def sqlite_fts_checkpoint_active(self) -> bool:
        """Whether the private SQLite checkpoint is currently dispatching."""
        ...

    def observe_sqlite_fts_shadow_write(self, table: str | None) -> None:
        """Observe engine storage writes for a known publication FTS5 index."""
        ...

    def confirm_sqlite_fts_writes(self, executed: bool) -> None:
        """Retain the observed FTS5 writes from the current native dispatch."""
        ...

    def sqlite_fts_shadow_is_touched(self, table: str | None) -> bool:
        """Match a shadow table of an FTS5 index touched in this generation."""
        ...

    owner_began: bool
    commit_authorized: bool
    native_outcome: str

    @property
    def control_violation(self) -> bool:
        """Attribution for the current dispatch, not historical failure state."""
        ...

    def dispatch_scope(self, connection: Any) -> AbstractContextManager[None]:
        """Refuse reentry before beginning a new actual driver dispatch."""
        ...

    def callback_scope(self) -> AbstractContextManager[None]:
        """Consume prior-policy results within their callback scope."""
        ...
