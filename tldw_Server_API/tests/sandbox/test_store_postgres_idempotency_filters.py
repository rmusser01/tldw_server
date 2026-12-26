from __future__ import annotations

import os
import time as _time

import pytest


def _has_psycopg() -> bool:


    try:
        import psycopg  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.integration
def test_postgres_idempotency_filters_with_iso_and_z(monkeypatch):
    dsn = os.getenv("SANDBOX_TEST_PG_DSN")
    if not dsn or not _has_psycopg():
        pytest.skip("Postgres DSN not provided or psycopg not installed")

    from tldw_Server_API.app.core.Sandbox.store import PostgresStore

    st = PostgresStore(dsn=dsn)
    # Ensure clean idempotency table for this test keyspace
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as con:
        with con.cursor() as cur:
            cur.execute("DELETE FROM sandbox_idempotency WHERE endpoint LIKE 'pgtest%' OR key LIKE 'pgtest%'")

    # Insert two records with controlled timestamps using monkeypatch on store.time.time
    base = _time.time()
    monkeypatch.setattr("tldw_Server_API.app.core.Sandbox.store.time.time", lambda: base - 60)
    st.store_idempotency(endpoint="pgtest/sessions", user_id="u1", key="pgtest-k1", body={"a": 1}, object_id="obj-1", response={"ok": True})
    monkeypatch.setattr("tldw_Server_API.app.core.Sandbox.store.time.time", lambda: base + 60)
    st.store_idempotency(endpoint="pgtest/sessions", user_id="u1", key="pgtest-k2", body={"b": 2}, object_id="obj-2", response={"ok": True})

    from datetime import datetime, timezone, timedelta
    def _z(dt):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.isoformat().replace("+00:00", "Z")

    reference = datetime.fromtimestamp(base, tz=timezone.utc)
    for offset, expected in ((-60, ["pgtest-k1"]), (0, []), (60, ["pgtest-k2"])):
        center = reference + timedelta(seconds=offset)
        filters = {
            "endpoint": "pgtest/sessions",
            "created_at_from": _z(center - timedelta(seconds=10)),
            "created_at_to": _z(center + timedelta(seconds=10)),
        }
        items = st.list_idempotency(**filters, limit=10, offset=0)
        assert [item["key"] for item in items] == expected
        assert st.count_idempotency(**filters) == len(expected)
