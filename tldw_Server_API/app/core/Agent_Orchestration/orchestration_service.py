"""Compatibility imports for the persistent orchestration API."""

from .db_factory import get_orchestration_db

__all__ = ["CycleDependencyError", "get_orchestration_db"]


class CycleDependencyError(ValueError):
    """Raised when a task dependency would create a cycle."""
