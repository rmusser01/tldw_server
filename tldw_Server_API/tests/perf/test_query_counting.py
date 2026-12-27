"""Tests for the SQLite query-counting helper used by perf batches (TASK-13512).

These pin the exact interface the later performance-remediation batches
assert against: ``count_statements`` (per-connection SQL statement counting
via ``sqlite3`` trace callbacks), ``count_connections`` (counting
``sqlite3.connect`` opens), and the ``query_counter`` fixture.

Per the controller ruling for TASK-13512, the fixture is NOT registered in
the root conftest; it is a plain importable helper. Importing ``query_counter``
into a test module (below) or a package conftest registers the fixture.
"""

from __future__ import annotations

import sqlite3

import pytest

from tldw_Server_API.tests.perf.query_counting import (
    count_connections,
    count_statements,
    query_counter,  # noqa: F401 -- imported to register the fixture
)

pytestmark = pytest.mark.unit


def test_count_statements_counts_selects() -> None:
    """Three SELECTs on an in-memory DB are each recorded: count == 3."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, value TEXT)")
        with count_statements(conn) as counter:
            for value in ("a", "b", "c"):
                conn.execute(
                    "SELECT id FROM t WHERE value = ?", (value,)
                ).fetchall()
        assert counter.count == 3
        assert all(
            statement.strip().upper().startswith("SELECT")
            for statement in counter.statements
        )
    finally:
        conn.close()


def test_count_statements_cleans_callback() -> None:
    """After the context exits the trace callback is unset.

    sqlite3 exposes no getter for the callback, so this is verified
    behaviourally: statements executed after the block are not recorded.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        with count_statements(conn) as counter:
            conn.execute("SELECT 1").fetchall()
        assert counter.count == 1

        conn.execute("SELECT 2").fetchall()
        conn.execute("SELECT 3").fetchall()
        assert counter.count == 1
    finally:
        conn.close()


def test_count_connections_counts_opens() -> None:
    """Two sqlite3.connect(":memory:") calls are counted as 2 opens.

    The patched connect still returns real, usable connections: later
    batches count opens while the code under test keeps working.
    """
    conns = []
    try:
        with count_connections() as counter:
            for _ in range(2):
                conns.append(sqlite3.connect(":memory:"))
            assert counter.count == 2
            conns[0].execute("SELECT 1").fetchall()
    finally:
        for conn in conns:
            conn.close()


def test_counter_filters_by_prefix() -> None:
    """count_matching("SELECT") counts only SELECTs and ignores INSERTs."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, value TEXT)")
        conn.commit()
        with count_statements(conn) as counter:
            conn.execute("INSERT INTO t (value) VALUES (?)", ("a",))
            conn.execute("INSERT INTO t (value) VALUES (?)", ("b",))
            conn.execute("SELECT id FROM t").fetchall()
        assert counter.count_matching("SELECT") == 1
        assert counter.count_matching("INSERT") == 2
        # Matching is case-insensitive, as documented.
        assert counter.count_matching("select") == 1
        # Implicit transaction statements (e.g. BEGIN) may also be recorded;
        # they simply do not match either prefix.
        assert counter.count >= 3
    finally:
        conn.close()


# The parameter is the fixture registered by the import above: pytest resolves
# it by name, so it must keep that name.
def test_query_counter_fixture_yields_working_counter(query_counter) -> None:  # noqa: F811 -- pytest injects the fixture by its imported name
    """The documented import path registers a usable query_counter fixture."""
    conn = sqlite3.connect(":memory:")
    try:
        with query_counter(conn) as counter:
            conn.execute("SELECT 1").fetchall()
            conn.execute("SELECT 2").fetchall()
        assert counter.count == 2
    finally:
        conn.close()
