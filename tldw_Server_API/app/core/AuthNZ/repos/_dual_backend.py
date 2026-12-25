"""Query helpers for AuthNZ repositories that run on a request transaction connection.

``get_db_transaction`` yields an asyncpg connection on PostgreSQL (``fetch``/``execute``
with ``$n`` placeholders and positional args) and an aiosqlite-style connection on
SQLite (``execute(sql, params)`` returning a cursor). Queries are written once with
``?`` placeholders; ``dollar`` rewrites them for asyncpg.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, TypeVar

import asyncpg

from tldw_Server_API.app.core.DB_Management.transaction_queries import (
    affected_rows,
    as_dict,
    dollar,
    execute,
    fetch_all,
    fetch_one,
    fetch_value,
    row_dict,
)

__all__ = [
    "affected_rows",
    "as_dict",
    "dollar",
    "execute",
    "fetch_all",
    "fetch_one",
    "fetch_value",
    "is_missing_table",
    "load_json",
    "row_dict",
]

_Container = TypeVar("_Container", dict, list)


def is_missing_table(exc: BaseException) -> bool:
    """Whether ``exc`` says the statement's table does not exist on this store."""
    return isinstance(exc, asyncpg.UndefinedTableError) or (
        isinstance(exc, sqlite3.OperationalError) and str(exc).startswith("no such table")
    )


def load_json(raw: Any, container: type[_Container]) -> _Container:
    """Decode a stored JSON blob, clamped to ``container`` (dict or list).

    Already-decoded values of the right type are copied; None, malformed JSON and
    JSON of the wrong shape ("[]" for a dict, "null", "123") all yield an empty container.
    """
    if isinstance(raw, (str, bytes, bytearray)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return container()
    return container(raw) if isinstance(raw, container) else container()
