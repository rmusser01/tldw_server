"""Bind trusted per-owner handles to a PostgreSQL transaction without switching principals."""

from typing import Any

from ..scope_context import get_scope
from .base import DatabaseBackend, DatabaseError


def bind_ledger_owner(backend: DatabaseBackend, connection: Any, owner: str) -> None:
    """Refuse conflicting ambient or connection scope before an empty read can authorize work."""
    scope = get_scope()
    if not owner.strip() or (scope is not None and str(scope.user_id) != owner):
        raise DatabaseError("Missing or conflicting ledger owner")
    if getattr(connection, "autocommit", False):
        raise DatabaseError("Ledger access requires a transaction")
    bound = backend.execute(
        "SELECT set_config('app.current_user_id', ?, true) "
        "WHERE COALESCE(NULLIF(current_setting('app.current_user_id', true), ''), ?) = ?",
        (owner, owner, owner),
        connection=connection,
    ).scalar
    if bound != owner:
        raise DatabaseError("Conflicting ledger connection owner")
