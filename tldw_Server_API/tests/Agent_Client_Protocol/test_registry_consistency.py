"""Shared ACP registry behavior across independently connected workers."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import agent_registry
from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import AgentRegistry
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB

pytestmark = pytest.mark.integration


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Advance the registry clock without changing SQLite or sleeping."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(agent_registry, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now))
    return clock


@pytest.fixture
def workers(tmp_path: Path, clock: SimpleNamespace) -> Iterator[tuple[AgentRegistry, AgentRegistry]]:
    """Load both catalogs before either worker writes."""
    path = str(tmp_path / "acp_sessions.db")
    config = tmp_path / "agents.yaml"
    config.write_text("agents:\n  - {type: shared, name: Static, default: true}\n", encoding="utf-8")
    with closing(ACPSessionsDB(path)) as first, closing(ACPSessionsDB(path)) as second:
        writer = AgentRegistry(str(config), db=first)
        reader = AgentRegistry(str(config), db=second)
        writer.load()
        reader.load()
        yield writer, reader


def test_remote_overrides_converge_with_unchanged_yaml(
    workers: tuple[AgentRegistry, AgentRegistry], clock: SimpleNamespace
) -> None:
    """The first read after each refresh interval sees the latest committed catalog."""
    writer, reader = workers
    assert [entry.name for entry in reader.entries] == ["Static"]
    writer.register_agent("shared", "Dynamic")
    clock.now += 1
    assert [entry.name for entry in reader.entries] == ["Dynamic"]
    writer.update_agent("shared", name="Edited")
    clock.now += 1
    assert [entry.name for entry in reader.entries] == ["Edited"]
    assert writer.deregister_agent("shared")
    clock.now += 1
    assert [entry.name for entry in reader.entries] == ["Static"]
    assert reader.default_type == "shared"


def test_patch_and_delete_use_current_durable_entry(workers: tuple[AgentRegistry, AgentRegistry]) -> None:
    """Admin requests may go to a different worker before its next scheduled refresh."""
    first, second = workers
    first.register_agent("shared", "Dynamic")
    updated = second.update_agent("shared", command="new-command")
    assert updated is not None and updated.name == "Dynamic"
    renamed = first.update_agent("shared", name="Changed")
    assert renamed is not None and renamed.command == "new-command"
    assert second.deregister_agent("shared")
    assert first.update_agent("shared", name="Resurrected") is None
    assert [entry.name for entry in first.entries] == ["Static"]


@pytest.mark.parametrize("operation", ["register", "update", "delete"])
def test_failed_commit_preserves_both_catalogs(
    workers: tuple[AgentRegistry, AgentRegistry], clock: SimpleNamespace, operation: str
) -> None:
    """A refused commit must leave the old override visible even after a refresh."""
    writer, reader = workers
    original = writer.register_agent("shared", "Committed")
    reader.load()
    conn = writer._db._get_conn()

    def refuse_commit(action: int, transaction: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_TRANSACTION and transaction == "COMMIT":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(refuse_commit)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            if operation == "register":
                writer.register_agent("shared", "Rejected")
            elif operation == "update":
                writer.update_agent("shared", name="Rejected")
            else:
                writer.deregister_agent("shared")
    finally:
        conn.set_authorizer(None)

    assert original.name == "Committed"
    assert writer.entries == reader.entries == [original]
    assert not conn.in_transaction
    assert reader.update_agent("shared", name="Recovered") is not None
    clock.now += 1
    assert [entry.name for entry in writer.entries] == ["Recovered"]
    assert [entry.name for entry in reader.entries] == ["Recovered"]


def test_api_only_catalog_refreshes_without_yaml(tmp_path: Path, clock: SimpleNamespace) -> None:
    """A registry without static entries also follows changes on its own connection."""
    with closing(ACPSessionsDB(str(tmp_path / "acp_sessions.db"))) as db:
        registry = AgentRegistry(str(tmp_path / "missing.yaml"), db=db)
        assert registry.entries == []
        db.save_agent_entry({"agent_type": "test", "name": "Persisted"})
        clock.now += 1
        assert [entry.name for entry in registry.entries] == ["Persisted"]


def test_reopening_connection_detects_writes_while_disconnected(
    workers: tuple[AgentRegistry, AgentRegistry], clock: SimpleNamespace
) -> None:
    """The same SQLite counter value on a fresh connection is not a cache hit."""
    writer, reader = workers
    reader._db.close()
    writer.register_agent("shared", "Changed")
    clock.now += 1
    assert [entry.name for entry in reader.entries] == ["Changed"]


def test_unchanged_registry_does_not_scan_rows_per_lookup(
    workers: tuple[AgentRegistry, AgentRegistry], clock: SimpleNamespace
) -> None:
    """Only one lightweight change check is needed for repeated lookups."""
    writer, reader = workers
    writer.register_agent("shared", "Changed")
    clock.now += 1
    assert [entry.name for entry in reader.entries] == ["Changed"]
    statements: list[str] = []
    conn = reader._db._get_conn()
    conn.set_trace_callback(statements.append)
    try:
        clock.now += 1
        for _ in range(10):
            assert reader.get_entry("shared") is not None
    finally:
        conn.set_trace_callback(None)
    assert len(statements) <= 1
    assert not any("agent_registry" in statement for statement in statements)


def test_failed_refresh_retains_snapshot_and_retries(
    workers: tuple[AgentRegistry, AgentRegistry], clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed read must neither acknowledge a new token nor allow stale patches."""
    writer, reader = workers
    writer.register_agent("shared", "Committed")
    reader.load()
    writer.update_agent("shared", name="New")

    def unavailable(source: str) -> None:
        raise sqlite3.OperationalError("unavailable")

    with monkeypatch.context() as changes:
        changes.setattr(reader._db, "list_agent_entries", unavailable)
        clock.now += 1
        assert [entry.name for entry in reader.entries] == ["Committed"]
        with pytest.raises(sqlite3.OperationalError):
            reader.update_agent("shared", command="stale")
    clock.now += 1
    assert [entry.name for entry in reader.entries] == ["New"]
