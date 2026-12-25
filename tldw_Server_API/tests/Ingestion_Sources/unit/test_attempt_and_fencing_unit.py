"""Unit tests for SourceAttempt fencing, ChaCha PG receipt authority, PG source locking, and synced doc savepoints."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
from tldw_Server_API.app.core.DB_Management.chacha.schema_bootstrap import (
    _ensure_ingestion_receipt_table_postgres,
    _ingestion_receipt_table_ready_postgres,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError
from tldw_Server_API.app.core.DB_Management.media_db.runtime import (
    synced_document_update_ops,
)
from tldw_Server_API.app.core.Ingestion_Sources.attempt import (
    LeaseLost,
    SourceAttempt,
    terminal_job,
)
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    lock_archive_source,
    lock_source_state,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = [pytest.mark.unit]


@pytest.mark.asyncio
async def test_renewable_lease_revocation_raises_lease_lost_and_clears_cancelling_count():
    jm = SimpleNamespace(renew_live_lease=lambda *a, **kw: False)
    attempt = SourceAttempt(jm, 1, "uuid-1", "lease-1", "w-1", 10)
    task = asyncio.current_task()
    assert task is not None
    assert task.cancelling() == 0

    with pytest.raises(LeaseLost):
        async with attempt.renewable(seconds=60, interval=0.005):
            await asyncio.sleep(5)

    assert attempt.lost.is_set()
    assert task.cancelling() == 0


@pytest.mark.asyncio
async def test_renewable_external_cancel_propagates_even_when_lost_is_set():
    entered = asyncio.Event()
    jm = SimpleNamespace(renew_live_lease=lambda *a, **kw: True)
    attempt = SourceAttempt(jm, 2, "uuid-2", "lease-2", "w-1", 10)

    async def runner():
        async with attempt.renewable(seconds=60, interval=10.0):
            attempt.lost.set()
            entered.set()
            await asyncio.sleep(5)

    worker_task = asyncio.create_task(runner())
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    worker_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker_task


@pytest.mark.asyncio
async def test_renewable_simultaneous_self_and_external_cancel_propagates_cancelled_error():
    revoking = asyncio.Event()
    release_renew = threading.Event()
    loop = asyncio.get_running_loop()

    def renew_live_lease(*_args, **_kwargs):
        loop.call_soon_threadsafe(revoking.set)
        release_renew.wait(timeout=5.0)
        return False

    jm = SimpleNamespace(renew_live_lease=renew_live_lease)
    attempt = SourceAttempt(jm, 3, "uuid-3", "lease-3", "w-1", 10)

    async def runner():
        async with attempt.renewable(seconds=60, interval=0.001):
            await asyncio.sleep(5)

    worker_task = asyncio.create_task(runner())
    await asyncio.wait_for(revoking.wait(), timeout=2.0)
    # Queue an external cancel while renewal is returning False (causing self-cancel too).
    worker_task.cancel()
    release_renew.set()
    with pytest.raises(asyncio.CancelledError):
        await worker_task


@pytest.mark.asyncio
async def test_renewable_external_cancel_during_finally_cleanup_propagates(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Sources import attempt as attempt_module

    real_cleanup = attempt_module.await_cancellation_safe_cleanup
    in_cleanup = asyncio.Event()
    finish_cleanup = asyncio.Event()

    async def slow_cleanup(awaitable):
        async def _gated():
            in_cleanup.set()
            await finish_cleanup.wait()
            return await awaitable

        return await real_cleanup(_gated())

    monkeypatch.setattr(attempt_module, "await_cancellation_safe_cleanup", slow_cleanup)
    jm = SimpleNamespace(renew_live_lease=lambda *a, **kw: True)
    attempt = SourceAttempt(jm, 4, "uuid-4", "lease-4", "w-1", 10)

    async def runner():
        async with attempt.renewable(seconds=60, interval=10.0):
            pass

    worker_task = asyncio.create_task(runner())
    await asyncio.wait_for(in_cleanup.wait(), timeout=2.0)
    worker_task.cancel()
    finish_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await worker_task


@pytest.mark.asyncio
async def test_renewable_self_cancel_after_body_exits_does_not_leak_cancelling_count():
    # Exercise the finally path when the body consumed the heartbeat's
    # cancellation. A callback posted by the renewal thread races its return.
    jm = SimpleNamespace(renew_live_lease=lambda *args, **kwargs: False)
    attempt = SourceAttempt(jm, 5, "uuid-5", "lease-5", "w-1", 10)
    task = asyncio.current_task()
    assert task is not None
    assert task.cancelling() == 0
    async with attempt.renewable(seconds=60, interval=0.001):
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.Event().wait(), timeout=2.0)
        assert attempt.lost.is_set()
        assert task.cancelling() == 1
    assert task.cancelling() == 0


@pytest.mark.asyncio
async def test_renewal_returning_after_body_exit_does_not_cancel_caller(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Sources import attempt as attempt_module

    cleanup = attempt_module.await_cancellation_safe_cleanup
    heartbeats = []

    async def observe_cleanup(heartbeat):
        heartbeats.append(heartbeat)
        return await cleanup(heartbeat)

    monkeypatch.setattr(attempt_module, "await_cancellation_safe_cleanup", observe_cleanup)
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def fail_renew(*_args, **_kwargs):
        loop.call_soon_threadsafe(started.set)
        if release.wait(timeout=5.0):
            loop.call_soon_threadsafe(finished.set)
        return False

    jm = SimpleNamespace(renew_live_lease=fail_renew)
    attempt = SourceAttempt(jm, 6, "uuid-6", "lease-6", "w-1", 10)
    task = asyncio.current_task()
    assert task is not None
    try:
        async with attempt.renewable(seconds=60, interval=0.001):
            await asyncio.wait_for(started.wait(), timeout=2.0)
        [heartbeat] = heartbeats
        assert heartbeat.done()
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), timeout=2.0)
    assert not attempt.lost.is_set()
    assert task.cancelling() == 0


def test_terminal_job_reclaims_non_numeric_active_job_id():
    called = []
    jm = SimpleNamespace(
        get_job=lambda jid: called.append(jid),
        owns_live_lease=lambda *a: False,
    )
    assert terminal_job(jm, "legacy-non-numeric-id") is True
    assert called == []


def test_renew_live_lease_rejects_empty_lease_id(monkeypatch):
    jm = JobManager.__new__(JobManager)
    connected = []
    monkeypatch.setattr(jm, "_connect", lambda *a, **kw: connected.append(True))
    assert jm.renew_live_lease(1, "", seconds=60) is False
    assert connected == []


def test_chacha_postgres_missing_receipts_fails_closed_for_runtime_role():
    executed: list[str] = []

    class FakeBackend:
        def table_exists(self, name: str, connection=None) -> bool:
            assert name == "ingestion_sink_receipts"
            return False

        def execute(self, sql: str, params=None, connection=None):
            executed.append(sql)
            if "pg_has_role" in sql:
                return SimpleNamespace(
                    rows=[
                        {
                            "owns_schema": False,
                            "has_marker": True,
                            "owns_marker": False,
                            "has_receipt": False,
                            "owns_receipt": None,
                        }
                    ]
                )
            raise AssertionError(f"Unexpected DDL or query for non-owner role: {sql}")

    backend = FakeBackend()
    ctx = SimpleNamespace(
        backend=backend,
        normalize_postgres_catalog_expression=ChaChaContext.normalize_postgres_catalog_expression,
    )
    with pytest.raises(SchemaError, match="schema owner"):
        _ingestion_receipt_table_ready_postgres(ctx, object(), repair=False)
    with pytest.raises(SchemaError, match="schema-owner authority"):
        _ensure_ingestion_receipt_table_postgres(backend, object())
    assert not any("CREATE TABLE" in stmt.upper() for stmt in executed)


@pytest.mark.parametrize("missing_kind", ["forcerowsecurity", "policy"])
def test_chacha_postgres_owner_repairs_existing_receipts_missing_rls_or_policy(missing_kind):
    predicate = "(owner_user_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text))"
    state = {
        "relrowsecurity": True,
        "relforcerowsecurity": missing_kind != "forcerowsecurity",
        "policy_present": missing_kind != "policy",
    }
    executed: list[str] = []

    class FakeBackend:
        def table_exists(self, name: str, connection=None) -> bool:
            return name == "ingestion_sink_receipts"

        def execute(self, sql: str, params=None, connection=None):
            executed.append(sql)
            if "pg_has_role" in sql:
                return SimpleNamespace(
                    rows=[
                        {
                            "owns_schema": True,
                            "has_marker": True,
                            "owns_marker": True,
                            "has_receipt": True,
                            "owns_receipt": True,
                        }
                    ]
                )
            if "policyname <> 'ingestion_sink_receipts_owner'" in sql:
                return SimpleNamespace(rows=[])
            if "LEFT JOIN pg_policies" in sql:
                if not state["policy_present"]:
                    return SimpleNamespace(
                        rows=[
                            {
                                "relrowsecurity": state["relrowsecurity"],
                                "relforcerowsecurity": state["relforcerowsecurity"],
                                "policyname": None,
                                "permissive": None,
                                "roles": None,
                                "cmd": None,
                                "qual": None,
                                "with_check": None,
                            }
                        ]
                    )
                return SimpleNamespace(
                    rows=[
                        {
                            "relrowsecurity": state["relrowsecurity"],
                            "relforcerowsecurity": state["relforcerowsecurity"],
                            "policyname": "ingestion_sink_receipts_owner",
                            "permissive": "PERMISSIVE",
                            "roles": "{public}",
                            "cmd": "ALL",
                            "qual": predicate,
                            "with_check": predicate,
                        }
                    ]
                )
            if "ENABLE ROW LEVEL SECURITY" in sql:
                state["relrowsecurity"] = True
            elif "FORCE ROW LEVEL SECURITY" in sql:
                state["relforcerowsecurity"] = True
            elif "CREATE POLICY ingestion_sink_receipts_owner" in sql:
                state["policy_present"] = True
            return SimpleNamespace(rows=[])

    backend = FakeBackend()
    ctx = SimpleNamespace(
        backend=backend,
        normalize_postgres_catalog_expression=ChaChaContext.normalize_postgres_catalog_expression,
    )
    # First pass (read-only check) signals repair needed instead of raising for schema owner.
    assert _ingestion_receipt_table_ready_postgres(ctx, object(), repair=False) is False
    # Locked migration pass repairs existing table idempotently.
    assert _ingestion_receipt_table_ready_postgres(ctx, object(), repair=True) is True
    assert state == {"relrowsecurity": True, "relforcerowsecurity": True, "policy_present": True}
    assert any("CREATE TABLE IF NOT EXISTS ingestion_sink_receipts" in stmt for stmt in executed)
    assert any("ENABLE ROW LEVEL SECURITY" in stmt for stmt in executed)
    assert any("FORCE ROW LEVEL SECURITY" in stmt for stmt in executed)
    assert any("DROP POLICY IF EXISTS ingestion_sink_receipts_owner" in stmt for stmt in executed)
    assert any("CREATE POLICY ingestion_sink_receipts_owner" in stmt for stmt in executed)


def test_chacha_postgres_owner_rejects_unexpected_receipt_policy():
    class FakeBackend:
        def execute(self, sql: str, params=None, connection=None):
            if "pg_has_role" in sql:
                return SimpleNamespace(
                    rows=[
                        {
                            "owns_schema": True,
                            "has_marker": True,
                            "owns_marker": True,
                            "has_receipt": True,
                            "owns_receipt": True,
                        }
                    ]
                )
            if "policyname <> 'ingestion_sink_receipts_owner'" in sql:
                return SimpleNamespace(rows=[{"?column?": 1}])
            return SimpleNamespace(rows=[])

    with pytest.raises(SchemaError, match="policy catalog drifted"):
        _ensure_ingestion_receipt_table_postgres(FakeBackend(), object())


@pytest.mark.asyncio
async def test_postgres_source_locks_use_for_update_without_pk_churn_and_consistent_order():
    pg_queries: list[tuple[str, tuple]] = []

    class FakePostgresConn:
        _authnz_profile_user_backend = "postgres"

        async def fetch(self, sql: str, *params):
            pg_queries.append((sql, params))
            if "FROM ingestion_source_state" in sql:
                return [{"active_job_id": "42", "source_id": 7}]
            return [
                {
                    "id": 7,
                    "user_id": 1,
                    "source_type": "archive_snapshot",
                    "sink_type": "notes",
                    "policy": "canonical",
                    "enabled": True,
                    "schedule_enabled": False,
                    "schedule_config_json": "{}",
                    "config_json": "{}",
                    "created_at": "2026-01-01 00:00:00",
                    "updated_at": "2026-01-01 00:00:00",
                    "active_job_id": "42",
                    "last_successful_snapshot_id": None,
                    "last_sync_started_at": None,
                    "last_sync_completed_at": None,
                    "last_sync_status": None,
                    "last_error": None,
                }
            ]

        async def execute(self, sql: str, *params):
            pg_queries.append((sql, params))
            return "UPDATE 1"

    conn = FakePostgresConn()
    state = await lock_source_state(conn, 7)
    assert state == {"active_job_id": "42", "source_id": 7}

    archive_source = await lock_archive_source(conn, source_id=7, user_id=1)
    assert archive_source["id"] == 7

    assert not any("UPDATE ingestion_source_state" in sql for sql, _ in pg_queries)
    lock_queries = [sql for sql, _ in pg_queries if "FOR UPDATE" in sql]
    assert len(lock_queries) == 3
    # Both lock helpers lock ingestion_source_state FOR UPDATE first (consistent state -> source lock order).
    assert lock_queries[0] == "SELECT active_job_id FROM ingestion_source_state WHERE source_id = $1 FOR UPDATE"
    assert lock_queries[1] == (
        "SELECT source_id FROM ingestion_source_state WHERE source_id = $1 "
        "AND EXISTS (SELECT 1 FROM ingestion_sources WHERE id = $2 AND user_id = $3) FOR UPDATE"
    )
    # Archive publication then locks only the source row, serializing with owner disable.
    assert lock_queries[2].rstrip().endswith("FOR UPDATE OF s")


@pytest.mark.parametrize("highlight_fails", [False, True])
def test_synced_document_update_postgres_savepoint_protects_outer_transaction(monkeypatch, highlight_fails):
    executed_sql: list[str] = []
    outer_conn = object()

    class FakeCollectionsDB:
        @staticmethod
        def mark_highlights_stale_on_backend(backend, user_id, media_id, content_hash, *, connection=None):
            assert connection is outer_conn
            if highlight_fails:
                raise BackendDatabaseError("simulated highlight table failure")

    class FakeMediaDB:
        client_id = "1"
        backend_type = BackendType.POSTGRESQL
        backend = SimpleNamespace(backend_type=BackendType.POSTGRESQL)

        def _get_current_utc_timestamp_str(self) -> str:
            return "2026-01-01T00:00:00Z"

        @contextmanager
        def transaction(self):
            yield outer_conn

        def _get_txn_conn(self):
            return outer_conn

        def _fetchone_with_connection(self, conn, query, params=()):
            if "SELECT uuid, version, title FROM Media" in query:
                return {"uuid": "media-uuid-1", "version": 1, "title": "Title"}
            if "SELECT * FROM Media" in query:
                return {"id": 10, "uuid": "media-uuid-1", "version": 2, "title": "Title"}
            return None

        def _execute_with_connection(self, conn, query, params=()):
            executed_sql.append(query)
            return SimpleNamespace(rowcount=1)

        def create_document_version(self, **_kwargs):
            return {"version_number": 2, "uuid": "doc-ver-2"}

        def _log_sync_event(self, *_args, **_kwargs):
            pass

        def _update_fts_media(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(synced_document_update_ops, "_COLLECTIONS_DB", FakeCollectionsDB)
    result = synced_document_update_ops.apply_synced_document_content_update(
        FakeMediaDB(),
        media_id=10,
        content="Updated content",
    )
    assert result["media_id"] == 10
    assert result["new_media_version"] == 2
    savepoint_sql = [sql for sql in executed_sql if "SAVEPOINT" in sql]
    if highlight_fails:
        assert savepoint_sql == [
            "SAVEPOINT tldw_mark_highlights_stale",
            "ROLLBACK TO SAVEPOINT tldw_mark_highlights_stale",
            "RELEASE SAVEPOINT tldw_mark_highlights_stale",
        ]
    else:
        assert savepoint_sql == [
            "SAVEPOINT tldw_mark_highlights_stale",
            "RELEASE SAVEPOINT tldw_mark_highlights_stale",
        ]
