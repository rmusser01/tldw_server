"""Tests for alert-rules shared connection reuse (TASK-13517 S6)."""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management import watchlist_alert_rules_db as rules

pytestmark = pytest.mark.unit


def test_alert_rules_reuses_connection(tmp_path: Path) -> None:
    db_path = str(tmp_path / "rules.db")
    rules.close_cached_connections()
    real_connect = sqlite3.connect
    opens = []

    def counting_connect(*args, **kwargs):
        opens.append(args[0] if args else kwargs.get("database"))
        return real_connect(*args, **kwargs)

    import unittest.mock as mock

    try:
        with mock.patch.object(sqlite3, "connect", counting_connect):
            rules.ensure_watchlist_alert_rules_table(db_path)
            rules.create_watchlist_alert_rule(db_path, user_id="u1", name="r1", condition_type="always")
            rules.list_watchlist_alert_rules(db_path, user_id="u1")
            rules.list_watchlist_alert_rules(db_path, user_id="u1")

        assert len(opens) == 1, f"expected one connection for four calls, got {opens}"
    finally:
        rules.close_cached_connections()


def test_concurrent_writes_serialize(tmp_path: Path) -> None:
    """Concurrent guard bodies on one connection cannot interleave transactions."""
    db_path = str(tmp_path / "rules2.db")
    rules.close_cached_connections()
    rules.ensure_watchlist_alert_rules_table(db_path)

    errors: list[Exception] = []

    def writer(n: int) -> None:
        try:
            for i in range(20):
                rules.create_watchlist_alert_rule(db_path, user_id=f"u{n}", name=f"r{n}-{i}", condition_type="always")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    try:
        threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        # count via connection directly (list requires user_id)
        conn = rules._get_connection(rules._trusted_db_path(db_path))
        count = conn.execute("SELECT COUNT(*) FROM watchlist_alert_rules").fetchone()[0]
        assert count == 80, count
    finally:
        rules.close_cached_connections()


def test_alert_rules_reopens_on_file_replace_and_closed_handle(tmp_path: Path) -> None:
    """Cache detects closed handles and replaced files (inode change) cleanly."""
    db_file = tmp_path / "rules_replace.db"
    db_path = str(db_file)
    rules.close_cached_connections()
    try:
        rules.ensure_watchlist_alert_rules_table(db_path)
        rules.create_watchlist_alert_rule(db_path, user_id="u1", name="before", condition_type="always")
        first_conn = rules._get_connection(rules._trusted_db_path(db_path))
        first_conn.close()

        # Closed handle must be reopened transparently.
        loaded = rules.list_watchlist_alert_rules(db_path, user_id="u1")
        assert [r.name for r in loaded] == ["before"]
        reopened_connection = rules._get_connection(rules._trusted_db_path(db_path))

        # Replace DB file with a fresh file (new inode).
        replacement = tmp_path / "replacement.db"
        fresh = sqlite3.connect(str(replacement))
        fresh.executescript(rules.ALERT_RULES_TABLE_SQL)
        fresh.commit()
        fresh.close()
        # Windows denies replacing an open SQLite file; POSIX keeps that control.
        if os.name == "nt":
            reopened_connection.close()
        replacement.replace(db_file)

        after = rules.list_watchlist_alert_rules(db_path, user_id="u1")
        assert after == []
        with pytest.raises(sqlite3.ProgrammingError):
            _ = reopened_connection.in_transaction
    finally:
        rules.close_cached_connections()


def test_alert_rules_lru_cache_bounds_connections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """LRU cache evicts and closes oldest connections when full."""
    rules.close_cached_connections()
    monkeypatch.setattr(rules, "_MAX_CACHED_CONNECTIONS", 2)
    try:
        p1 = str(tmp_path / "lru1.db")
        p2 = str(tmp_path / "lru2.db")
        p3 = str(tmp_path / "lru3.db")
        rules.ensure_watchlist_alert_rules_table(p1)
        c1 = rules._get_connection(rules._trusted_db_path(p1))
        rules.ensure_watchlist_alert_rules_table(p2)
        rules.ensure_watchlist_alert_rules_table(p3)

        assert len(rules._CONNECTION_CACHE) == 2
        assert rules._trusted_db_path(p1) not in rules._CONNECTION_CACHE
        with pytest.raises(sqlite3.ProgrammingError):
            _ = c1.in_transaction
    finally:
        rules.close_cached_connections()


def test_alert_rules_replacement_releases_windows_target_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model Windows sharing denial while retaining real SQLite handles and files."""
    real_connect = sqlite3.connect
    real_replace = Path.replace
    opened: list[tuple[Path, sqlite3.Connection]] = []
    owned_paths = {(tmp_path / name).resolve() for name in ("rules_replace.db", "replacement.db")}

    def connect(database, *args, **kwargs):
        connection = real_connect(database, *args, **kwargs)
        path = Path(database).resolve()
        if path in owned_paths:
            opened.append((path, connection))
        return connection

    class WindowsSharingPath(type(tmp_path)):
        def replace(self, target):
            affected = {self.resolve(), Path(target).resolve()}
            for path, connection in opened:
                if path not in affected:
                    continue
                try:
                    _ = connection.in_transaction
                except sqlite3.ProgrammingError:
                    continue
                raise PermissionError("Windows denies replacement while an owned SQLite handle is open")
            return real_replace(self, target)

    sqlite = SimpleNamespace(**vars(sqlite3))
    sqlite.connect = connect
    monkeypatch.setitem(globals(), "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(globals(), "sqlite3", sqlite)
    monkeypatch.setattr(rules, "sqlite3", sqlite)
    try:
        test_alert_rules_reopens_on_file_replace_and_closed_handle(WindowsSharingPath(tmp_path))
    finally:
        for _, connection in opened:
            connection.close()


def test_alert_rules_invalidates_changed_identity_and_closes_owned_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed identity must retire the real owner, even without a native rename."""
    db_path = str(tmp_path / "identity.db")
    rules.close_cached_connections()
    old_connection = None
    try:
        rules.ensure_watchlist_alert_rules_table(db_path)
        rules.create_watchlist_alert_rule(db_path, user_id="u1", name="retained", condition_type="always")
        trusted = rules._trusted_db_path(db_path)
        old_connection, old_lock = rules._get_connection_and_lock(trusted)
        device, inode = rules._stat_path(trusted)
        assert inode is not None
        real_stat_path = rules._stat_path
        monkeypatch.setattr(
            rules, "_stat_path", lambda path: (device, inode + 1) if path == trusted else real_stat_path(path)
        )

        current_connection, current_lock = rules._get_connection_and_lock(trusted)

        assert current_connection is not old_connection
        assert current_lock is old_lock
        with pytest.raises(sqlite3.ProgrammingError):
            _ = old_connection.in_transaction
        assert [row.name for row in rules.list_watchlist_alert_rules(db_path, user_id="u1")] == ["retained"]
    finally:
        rules.close_cached_connections()
        if old_connection is not None:
            old_connection.close()
