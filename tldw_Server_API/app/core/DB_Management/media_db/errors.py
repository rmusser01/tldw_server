"""Shared Media DB error types for extracted package modules."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import ConnectionUnavailableError


class DatabaseError(Exception):
    """Base exception for database related errors."""


class MediaConnectionUnavailableError(DatabaseError, ConnectionUnavailableError):
    """A Media DB call that could not check out a connection. Callers can catch either base."""


def wrapper_type(exc: BaseException) -> type[DatabaseError]:
    """Return the type to wrap ``exc`` in, so "no connection was available" stays recognisable."""
    return MediaConnectionUnavailableError if isinstance(exc, ConnectionUnavailableError) else DatabaseError


class MediaDatabaseFileNotFound(FileNotFoundError):
    """An existing-only SQLite open verified that its database path is absent."""


class SchemaError(DatabaseError):
    """Exception for schema version mismatches or migration failures."""


class InputError(ValueError):
    """Custom exception for input validation errors."""


class InactiveMediaParentError(InputError):
    """The requested media parent is unavailable for a public content write."""


class ConflictError(DatabaseError):
    """Indicates a conflict due to concurrent modification (version mismatch)."""

    def __init__(
        self,
        message: str = "Conflict detected: Record modified concurrently.",
        entity: str | None = None,
        identifier: Any = None,
    ) -> None:
        super().__init__(message)
        self.entity = entity
        self.identifier = identifier

    def __str__(self) -> str:
        base = super().__str__()
        details: list[str] = []
        if self.entity:
            details.append(f"Entity: {self.entity}")
        if self.identifier is not None:
            details.append(f"ID: {self.identifier}")
        return f"{base} ({', '.join(details)})" if details else base


class TemplateNameConflict(InputError):
    """An active chunking template already owns this name."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Template with name '{name}' already exists")
