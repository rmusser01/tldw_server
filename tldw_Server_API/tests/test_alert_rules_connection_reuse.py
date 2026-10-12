"""Tests for alert-rules shared connection reuse (TASK-13517 S6)."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import watchlist_alert_rules_db as rules

pytestmark = pytest.mark.unit


def test_alert_rules_reuses_connection(tmp_path: Path) -> None:
    db_path = str(tmp_path / "rules.db")
    rules._CONNECTION_CACHE.clear()
    rules._CONNECTION_LOCKS.clear()
    real_connect = sqlite3.connect
    opens = []

    def counting_connect(*args, **kwargs):
        opens.append(args[0] if args else kwargs.get("database"))
        return real_connect(*args, **kwargs)

    original_get = rules._get_connection

    import unittest.mock as mock

    with mock.patch.object(sqlite3, "connect", counting_connect):
        rules.ensure_watchlist_alert_rules_table(db_path)
        rules.create_watchlist_alert_rule(db_path, user_id="u1", name="r1", condition_type="always")
        rules.list_watchlist_alert_rules(db_path, user_id="u1")
        rules.list_watchlist_alert_rules(db_path, user_id="u1")

    assert len(opens) == 1, f"expected one connection for four calls, got {opens}"
    # cleanup cached connection for tmp db
    conn = rules._CONNECTION_CACHE.pop(rules._trusted_db_path(db_path), None)
    if conn is not None:
        conn.close()


def test_concurrent_writes_serialize(tmp_path: Path) -> None:
    """Concurrent guard bodies on one connection cannot interleave transactions."""
    db_path = str(tmp_path / "rules2.db")
    rules._CONNECTION_CACHE.clear()
    rules._CONNECTION_LOCKS.clear()
    rules.ensure_watchlist_alert_rules_table(db_path)

    errors: list[Exception] = []

    def writer(n: int) -> None:
        try:
            for i in range(20):
                rules.create_watchlist_alert_rule(
                    db_path, user_id=f"u{n}", name=f"r{n}-{i}", condition_type="always"
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    total = len(rules.list_watchlist_alert_rules(db_path, user_id=None)) if False else None
    # count via connection directly (list requires user_id)
    conn = rules._get_connection(db_path)
    count = conn.execute("SELECT COUNT(*) FROM watchlist_alert_rules").fetchone()[0]
    assert count == 80, count
    conn.close()
    rules._CONNECTION_CACHE.clear()
    rules._CONNECTION_LOCKS.clear()
