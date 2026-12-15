"""SQLite query-counting helpers for performance tests (TASK-13512).

Later performance-remediation batches assert things like "this code path
issues N SQL statements" and "N sqlite3 connections were opened". This
module provides the two context managers those tests use:

- ``count_statements(conn)`` installs a ``sqlite3`` trace callback on a
  single connection and records every SQL statement executed on it
  (the same mechanism the Workflows suite wires up ad hoc).
- ``count_connections()`` patches ``sqlite3.connect`` (via
  ``unittest.mock.patch``) to count connection opens while still
  returning real, usable connections.

Notes for tests asserting exact statement counts:

- Under Python's default (legacy) transaction control, implicit
  ``BEGIN``/``COMMIT`` statements are traced too. Count windows that mix
  reads and writes will see them; count windows containing only reads
  (or connections opened with ``isolation_level=None``) will not.
- ``count_statements`` replaces any trace callback already installed on
  the connection (``sqlite3`` provides no getter, so a previous callback
  cannot be restored) and unsets the callback when the block exits. Do
  not nest ``count_statements`` on the same connection.

The ``query_counter`` fixture is intentionally NOT registered in the root
conftest (controller ruling for TASK-13512); it is a plain importable
helper. Import the context managers directly
(``from tldw_Server_API.tests.perf.query_counting import count_statements``),
and import ``query_counter`` into a test module or package conftest to
register the fixture there.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from unittest import mock

import pytest


class QueryCounter:
    """Records SQL statements executed on a connection via its trace callback."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def _on_statement(self, statement: str) -> None:
        """Trace-callback target; called once per executed SQL statement."""
        self.statements.append(statement)

    @property
    def count(self) -> int:
        """Number of statements recorded so far."""
        return len(self.statements)

    def count_matching(self, prefix: str) -> int:
        """Return how many recorded statements start with ``prefix``.

        Matching is case-insensitive and ignores leading whitespace, so
        ``count_matching("SELECT")`` ignores INSERTs (and implicit
        BEGIN/COMMIT statements).
        """
        wanted = prefix.upper()
        return sum(
            1
            for statement in self.statements
            if statement.strip().upper().startswith(wanted)
        )


class ConnectionCounter:
    """Counts ``sqlite3.connect`` calls made while ``count_connections`` is active."""

    def __init__(self) -> None:
        self._count = 0

    def _on_open(self) -> None:
        self._count += 1

    @property
    def count(self) -> int:
        """Number of connections opened so far."""
        return self._count


@contextlib.contextmanager
def count_statements(conn: sqlite3.Connection) -> Iterator[QueryCounter]:
    """Count SQL statements executed on ``conn`` inside the ``with`` block.

    Works on any ``sqlite3.Connection``, including the per-user databases
    opened by the ChaChaNotes/Media code paths.

    Yields:
        A ``QueryCounter`` with ``.statements``, ``.count`` and
        ``.count_matching(prefix)``.
    """
    counter = QueryCounter()
    conn.set_trace_callback(counter._on_statement)
    try:
        yield counter
    finally:
        conn.set_trace_callback(None)


@contextlib.contextmanager
def count_connections() -> Iterator[ConnectionCounter]:
    """Count ``sqlite3.connect`` opens inside the ``with`` block.

    Patches ``sqlite3.connect`` with ``unittest.mock.patch``; the wrapper
    delegates to the real ``sqlite3.connect`` so code under test keeps
    receiving genuine connections. Only calls made through the
    ``sqlite3`` module attribute (the normal ``sqlite3.connect(...)``
    call form) are counted.
    """
    counter = ConnectionCounter()
    real_connect = sqlite3.connect

    def counting_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        counter._on_open()
        return conn

    with mock.patch("sqlite3.connect", counting_connect):
        yield counter


@pytest.fixture
def query_counter() -> Callable[[sqlite3.Connection], AbstractContextManager[QueryCounter]]:
    """Fixture form of :func:`count_statements`.

    Not registered in the root conftest (controller ruling, TASK-13512).
    Import it into a test module or package conftest to register the
    fixture there::

        from tldw_Server_API.tests.perf.query_counting import query_counter  # noqa: F401

        def test_foo(query_counter):
            with query_counter(conn) as counter:
                ...
    """
    return count_statements
