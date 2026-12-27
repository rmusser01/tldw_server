"""Check the PostgreSQL replay receipt filters with UTC timestamp windows."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.Sandbox.store import PostgresStore

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


@pytest.mark.integration
@pytest.mark.postgres
def test_postgres_idempotency_filters_with_iso_and_z(monkeypatch, pg_temp_db):
    store = PostgresStore(dsn=pg_temp_db["dsn"])
    endpoint = "pgtest/sessions"
    base = time.time()
    for index, offset in enumerate((-60, 60), start=1):
        with monkeypatch.context() as patch:
            patch.setattr(time, "time", lambda delta=offset: base + delta)
            store.store_idempotency(
                endpoint=endpoint,
                user_id="u1",
                key=f"pgtest-k{index}",
                body={"index": index},
                object_id=f"obj-{index}",
                response={"ok": True},
            )

    def timestamp(offset: int) -> str:
        return datetime.fromtimestamp(base + offset, tz=timezone.utc).isoformat().replace("+00:00", "Z")

    # Each 20-second window contains either one known receipt or the gap between them.
    for center, expected in [(-60, ["pgtest-k1"]), (0, []), (60, ["pgtest-k2"])]:
        window = {"created_at_from": timestamp(center - 10), "created_at_to": timestamp(center + 10)}
        items = store.list_idempotency(endpoint=endpoint, limit=10, offset=0, **window)
        assert [item["key"] for item in items] == expected
        assert store.count_idempotency(endpoint=endpoint, **window) == len(expected)
