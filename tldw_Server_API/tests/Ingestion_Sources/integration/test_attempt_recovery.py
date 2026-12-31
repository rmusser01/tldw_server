"""Crash tests use separate durable Jobs, source catalog, and product stores."""

import asyncio
from contextlib import asynccontextmanager

import aiosqlite
import pytest

from tldw_Server_API.app.core.Ingestion_Sources.service import (
    create_source,
    ensure_ingestion_sources_schema,
    list_source_items,
    list_source_snapshots,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import ingestion_sources_worker as worker

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class Crash(BaseException):
    """Simulate a killed process without running application exception handlers."""


class Catalog:
    def __init__(self, path):
        self.path = path

    @asynccontextmanager
    async def transaction(self):
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("BEGIN")
            yield db
            await db.commit()

    acquire = transaction


@pytest.fixture
async def runtime(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "note.md"
    path.write_text("# First")
    monkeypatch.setenv("INGESTION_SOURCE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.sqlite"))
    monkeypatch.setenv("INGESTION_SOURCES_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    catalog = Catalog(tmp_path / "source.sqlite")

    async def pool():
        return catalog

    jm = JobManager()
    monkeypatch.setattr(worker, "get_db_pool", pool)
    monkeypatch.setattr(worker, "JobManager", lambda: jm)
    async with catalog.transaction() as db:
        await ensure_ingestion_sources_schema(db)
    return path, catalog, jm


async def make_source(catalog, path, sink, policy="canonical"):
    async with catalog.transaction() as db:
        return (
            await create_source(
                db,
                user_id=1,
                payload={
                    "source_type": "local_directory",
                    "sink_type": sink,
                    "policy": policy,
                    "config": {"path": str(path.parent)},
                },
            )
        )["id"]


def enqueue(jm, source):
    return jm.create_job(
        domain=worker.DOMAIN, queue="default", job_type="sync", owner_user_id="1", payload={"source_id": source}
    )


def acquire(jm):
    return jm.acquire_next_job(domain=worker.DOMAIN, queue="default", worker_id="w", lease_seconds=120)


async def process(jm, job, source):
    await worker._process_sync_job(
        jm, jid=job["id"], lease_id=job["lease_id"], worker_id="w", source_id=source, user_id=1
    )


@pytest.mark.parametrize("sink", ["notes", "media"])
@pytest.mark.parametrize("boundary", ["create", "update", "ack"])
async def test_redelivery_replays_one_committed_product_and_snapshot(runtime, monkeypatch, sink, boundary):
    path, catalog, jm = runtime
    source = await make_source(catalog, path, sink)
    if boundary == "update":
        enqueue(jm, source)
        await process(jm, acquire(jm), source)
        path.write_text("# Second")
    enqueue(jm, source)
    job = acquire(jm)

    async def crash_after_product(*args, **kwargs):
        raise Crash()

    def crash_after_catalog(*args, **kwargs):
        raise Crash()

    with monkeypatch.context() as patch:
        if boundary == "ack":
            patch.setattr(jm, "complete_job", crash_after_catalog)
        else:
            patch.setattr(worker, "upsert_source_item", crash_after_product)
        with pytest.raises(Crash):
            await process(jm, job, source)

    assert jm.release_job(job["id"], worker_id="w", lease_id=job["lease_id"], enforce=True)
    replacement = acquire(jm)
    assert replacement["lease_id"] != job["lease_id"]
    await process(jm, replacement, source)
    async with catalog.transaction() as db:
        items = await list_source_items(db, source_id=source)
        snapshots = await list_source_snapshots(db, source_id=source)
    versions = 2 if boundary == "update" else 1
    assert len(snapshots) == versions
    assert len(items) == 1
    assert jm.get_job(job["id"])["result"]["processed"] == 1
    product = worker._create_sink_db(sink_type=sink, user_id=1)
    if sink == "notes":
        notes = product.list_notes(limit=20)
        assert [(n["id"], n["version"]) for n in notes] == [(items[0]["binding"]["note_id"], versions)]
        assert items[0]["sync_status"] == "sync_managed"
    else:
        from tldw_Server_API.app.core.DB_Management.media_db.api import get_document_version

        assert get_document_version(product, items[0]["binding"]["media_id"])["version_number"] == versions


async def test_cancel_during_scan_prevents_product_and_catalog_publication(runtime, monkeypatch):
    path, catalog, jm = runtime
    source = await make_source(catalog, path, "notes")
    enqueue(jm, source)
    acquired = acquire(jm)
    scan = worker._load_current_source_snapshot

    async def cancel_during_scan(**kwargs):
        result = await scan(**kwargs)
        jm.cancel_job(acquired["id"])
        return result

    monkeypatch.setattr(worker, "_load_current_source_snapshot", cancel_during_scan)
    await process(jm, acquired, source)
    async with catalog.transaction() as db:
        assert not await list_source_items(db, source_id=source)
        assert not await list_source_snapshots(db, source_id=source)
    assert not worker._create_sink_db(sink_type="notes", user_id=1).list_notes(limit=20)
    assert jm.get_job(acquired["id"])["status"] == "cancelled"


async def test_lease_renewal_keeps_long_scan_alive(runtime, monkeypatch):
    path, catalog, jm = runtime
    source = await make_source(catalog, path, "notes")
    enqueue(jm, source)
    job = acquire(jm)
    # Compress wall time while retaining the 120-second production lease duration.
    elapsed = 0
    expiry = 120
    renewals = 0
    loop = asyncio.get_running_loop()
    renewed = asyncio.Event()
    scan = worker._load_current_source_snapshot
    real_renew = jm.renew_live_lease

    def renew(*args, **kwargs):
        nonlocal expiry, renewals
        assert elapsed < expiry
        expiry = elapsed + kwargs["seconds"]
        renewals += 1
        result = real_renew(*args, **kwargs)
        loop.call_soon_threadsafe(renewed.set)
        return result

    async def long_scan(**kwargs):
        nonlocal elapsed
        for _ in range(5):
            renewed.clear()
            await asyncio.wait_for(renewed.wait(), timeout=5.0)
            elapsed += 35
        assert renewals >= 5
        assert expiry > elapsed
        return await scan(**kwargs)

    monkeypatch.setattr(worker, "_RENEW_INTERVAL", 0.005, raising=False)
    monkeypatch.setattr(worker, "_load_current_source_snapshot", long_scan)
    monkeypatch.setattr(jm, "renew_live_lease", renew)
    await process(jm, job, source)
    assert jm.get_job(job["id"])["status"] == "completed"


async def test_replacement_and_unrelated_sources_progress_on_same_event_loop(runtime, monkeypatch):
    path, catalog, jm = runtime
    first = await make_source(catalog, path, "media")
    second = await make_source(catalog, path, "media")
    for source in (first, second):
        enqueue(jm, source)
    old, independent = acquire(jm), acquire(jm)
    original = worker._load_current_source_snapshot
    entered, resume = asyncio.Event(), asyncio.Event()

    async def slow_scan(**kwargs):
        result = await original(**kwargs)
        if kwargs["source"]["id"] == first and not entered.is_set():
            entered.set()
            await resume.wait()
        return result

    monkeypatch.setattr(worker, "_load_current_source_snapshot", slow_scan)
    async with asyncio.timeout(20):
        stale = asyncio.create_task(process(jm, old, first))
        await entered.wait()
        assert jm.release_job(old["id"], worker_id="w", lease_id=old["lease_id"], enforce=True)
        replacement = acquire(jm)
        await asyncio.gather(process(jm, independent, second), process(jm, replacement, first))
        resume.set()
        await stale
    async with catalog.transaction() as db:
        assert len(await list_source_snapshots(db, source_id=first)) == 1
        assert len(await list_source_snapshots(db, source_id=second)) == 1
        (first_item,) = await list_source_items(db, source_id=first)
        (second_item,) = await list_source_items(db, source_id=second)
    assert first_item["binding"]["media_id"] != second_item["binding"]["media_id"]


async def test_next_job_reconciles_terminal_lock_and_unbound_removed_note(runtime, monkeypatch):
    path, catalog, jm = runtime
    source = await make_source(catalog, path, "notes")
    enqueue(jm, source)
    interrupted = acquire(jm)

    async def kill(*args, **kwargs):
        raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(worker, "upsert_source_item", kill)
        with pytest.raises(Crash):
            await process(jm, interrupted, source)
    assert jm.fail_job(
        interrupted["id"],
        error="interrupted",
        worker_id="w",
        lease_id=interrupted["lease_id"],
        enforce=True,
        retryable=False,
    )
    path.unlink()
    enqueue(jm, source)
    await process(jm, acquire(jm), source)
    async with catalog.transaction() as db:
        (item,) = await list_source_items(db, source_id=source)
        assert not item["present_in_source"]
    product = worker._create_sink_db(sink_type="notes", user_id=1)
    assert len(product.list_deleted_notes(limit=20)) == 1
    assert not product.list_notes(limit=20)


async def test_database_clock_will_not_renew_expired_or_cancelled_attempt(runtime):
    import sqlite3

    path, catalog, jm = runtime
    source = await make_source(catalog, path, "notes")
    for _ in range(2):
        enqueue(jm, source)
    expired, cancelled = acquire(jm), acquire(jm)
    with sqlite3.connect(jm.db_path) as conn:
        conn.execute("UPDATE jobs SET leased_until=DATETIME('now', '-1 second') WHERE id=?", (expired["id"],))
    assert not jm.renew_live_lease(expired["id"], expired["lease_id"], seconds=120)
    assert jm.cancel_job(cancelled["id"])
    assert not jm.renew_live_lease(cancelled["id"], cancelled["lease_id"], seconds=120)


async def test_scheduler_preserves_same_job_reclaimed_before_catalog_lock(runtime, monkeypatch):
    import sqlite3

    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.core.Ingestion_Sources.attempt import SourceAttempt
    from tldw_Server_API.app.services import ingestion_sources_scheduler as scheduler

    path, catalog, jm = runtime
    source = await make_source(catalog, path, "notes")
    enqueue(jm, source)
    old = acquire(jm)
    await SourceAttempt(jm, old["id"], old["uuid"], old["lease_id"], "w", source).claim(catalog)
    async with catalog.transaction() as db:
        await db.execute("UPDATE ingestion_sources SET schedule_enabled=1 WHERE id=?", (source,))
    with sqlite3.connect(jm.db_path) as conn:
        conn.execute("UPDATE jobs SET leased_until=DATETIME('now', '-1 minute') WHERE id=?", (old["id"],))
    take_lock = scheduler.lock_source_state

    async def reclaim_before_lock(db, sid):
        assert jm.release_job(old["id"], worker_id="w", lease_id=old["lease_id"], enforce=True)
        new = acquire(jm)
        await SourceAttempt(jm, new["id"], new["uuid"], new["lease_id"], "w", sid).claim(catalog)
        return await take_lock(db, sid)

    monkeypatch.setattr(scheduler, "get_db_pool", worker.get_db_pool)
    monkeypatch.setattr(scheduler, "JobManager", lambda: jm)
    monkeypatch.setattr(scheduler, "lock_source_state", reclaim_before_lock)
    await scheduler._IngestionSourcesScheduler()._scan_once()
    async with catalog.transaction() as db:
        state = await service.get_source_by_id(db, source_id=source)
        assert state["active_job_id"] == str(old["id"])
        record = await service.source_attempt(db, source, old["uuid"])
        assert record["lease_id"] != old["lease_id"]


@pytest.mark.parametrize("canonical_appended", [False, True])
async def test_replacement_repairs_only_committed_canonical_notes(runtime, tmp_path, monkeypatch, canonical_appended):
    from tldw_Server_API.tests.Ingestion_Sources.test_notes_sink import _active_sync_stack

    path, catalog, jm = runtime
    notes, sync_store, _ = _active_sync_stack(tmp_path, monkeypatch)
    monkeypatch.setattr(worker, "_create_sink_db", lambda **kwargs: notes)
    source = await make_source(catalog, path, "notes", policy="import_only")
    enqueue(jm, source)
    interrupted = acquire(jm)
    original = worker._apply_change_to_sink

    def interrupt_canonical_command(**kwargs):
        if canonical_appended:
            original(**kwargs)
        raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_apply_change_to_sink", interrupt_canonical_command)
        with pytest.raises(Crash):
            await process(jm, interrupted, source)
    assert jm.cancel_job(interrupted["id"])
    assert jm.finalize_cancelled(
        interrupted["id"], expected_uuid=interrupted["uuid"], worker_id="w", lease_id=interrupted["lease_id"]
    )
    path.unlink()
    enqueue(jm, source)
    successor = acquire(jm)
    await process(jm, successor, source)
    assert jm.get_job(successor["id"])["status"] == "completed"
    assert len(notes.list_notes(limit=20)) == int(canonical_appended)
    envelopes = sync_store.list_envelopes_after("dataset-1", 0)
    assert len([event for event in envelopes if event.domain == "notes.note"]) == int(canonical_appended)
    async with catalog.transaction() as db:
        items = await list_source_items(db, source_id=source)
        assert len(items) == int(canonical_appended)
        if items:
            assert not items[0]["present_in_source"]
            assert items[0]["binding"]["note_id"] == notes.list_notes(limit=20)[0]["id"]


async def test_worker_survives_driver_contention_with_owner_scoped_fence(runtime, monkeypatch):
    import sqlite3

    path, catalog, jm = runtime
    blocked = await make_source(catalog, path, "notes")
    following = await make_source(catalog, path, "notes")
    blocked_job, next_job = enqueue(jm, blocked), enqueue(jm, following)
    original_guard = jm.lock_live_lease
    original_acquire = jm.acquire_next_job
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    scopes = []

    def acquire_with_scope(**kwargs):
        scopes.append(
            (
                JobManager._RLS_IS_ADMIN.get(),
                JobManager._RLS_OWNER_USER_ID.get(),
                JobManager._RLS_DOMAIN_ALLOWLIST.get(),
            )
        )
        row = original_acquire(**kwargs)
        if row is None:
            loop.call_soon_threadsafe(stop.set)
        return row

    def contended_guard(jid, lease):
        scopes.append(
            (
                JobManager._RLS_IS_ADMIN.get(),
                JobManager._RLS_OWNER_USER_ID.get(),
                JobManager._RLS_DOMAIN_ALLOWLIST.get(),
            )
        )
        if jid == blocked_job["id"]:
            raise sqlite3.OperationalError("database is locked")
        return original_guard(jid, lease)

    monkeypatch.setattr(jm, "acquire_next_job", acquire_with_scope)
    monkeypatch.setattr(jm, "lock_live_lease", contended_guard)
    await asyncio.wait_for(worker.run_ingestion_sources_worker(stop), 20)
    assert set(scopes) == {(True, None, worker.DOMAIN), (False, "1", worker.DOMAIN)}
    assert jm.get_job(next_job["id"])["status"] == "completed"
    async with catalog.transaction() as db:
        assert not await list_source_items(db, source_id=blocked)
        assert not await list_source_snapshots(db, source_id=blocked)
        assert len(await list_source_snapshots(db, source_id=following)) == 1


@pytest.mark.parametrize("sink", ["notes", "media"])
async def test_current_product_schema_reopens_with_additive_receipts(runtime, sink):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.ingestion_sink_receipts import IngestionSinkReceipts
    from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
        reset_schema_verification_cache,
    )

    path, catalog, jm = runtime
    source = await make_source(catalog, path, sink)
    enqueue(jm, source)
    await process(jm, acquire(jm), source)
    db_path = DatabasePaths.get_chacha_db_path(1) if sink == "notes" else DatabasePaths.get_media_db_path(1)
    # The repair marker tracks SQLite DDL, not a product migration.
    version_query = (
        "SELECT * FROM db_schema_version WHERE schema_name != 'chacha_sqlite_repairs_v1' ORDER BY schema_name"
        if sink == "notes" else "SELECT * FROM schema_version"
    )
    with sqlite3.connect(db_path) as conn:
        version = conn.execute(version_query).fetchall()
        conn.execute("DROP TABLE ingestion_sink_receipts")
    reset_schema_verification_cache()  # Model a new worker after deploying over a current database.
    product = worker._create_sink_db(sink_type=sink, user_id=1)
    assert IngestionSinkReceipts(product, sink, source).identities() == []
    with sqlite3.connect(db_path) as conn:
        assert conn.execute(version_query).fetchall() == version
        if sink == "notes":
            marker = conn.execute(
                "SELECT version FROM db_schema_version WHERE schema_name = 'chacha_sqlite_repairs_v1'"
            ).fetchone()
            assert marker == conn.execute("PRAGMA schema_version").fetchone()
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    async with catalog.transaction() as db:
        (item,) = await list_source_items(db, source_id=source)
    if sink == "notes":
        assert product.get_note_by_id(item["binding"]["note_id"])["content"] == "# First"
    else:
        from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id

        assert get_media_by_id(product, item["binding"]["media_id"])["content"] == "# First"


@pytest.mark.parametrize("drift", [None, "forcerowsecurity", "foreign_policy", "check"])
async def test_notes_receipt_runtime_requires_one_forced_owner_policy(drift):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
    from tldw_Server_API.app.core.DB_Management.chacha.schema_bootstrap import _verify_ingestion_receipt_owner_policy
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    predicate = "(owner_user_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text))"
    policy = {
        "relrowsecurity": True,
        "relforcerowsecurity": True,
        "policyname": "ingestion_sink_receipts_owner",
        "permissive": "PERMISSIVE",
        "roles": "{public}",
        "cmd": "ALL",
        "qual": predicate,
        "with_check": predicate,
    }
    rows = [policy]
    if drift == "forcerowsecurity":
        policy["relforcerowsecurity"] = False
    elif drift == "foreign_policy":
        rows.append(dict(policy, policyname="unexpected"))
    elif drift == "check":
        policy["with_check"] = "true"
    ctx = SimpleNamespace(
        backend=SimpleNamespace(execute=lambda *a, **kw: SimpleNamespace(rows=rows)),
        normalize_postgres_catalog_expression=ChaChaContext.normalize_postgres_catalog_expression,
    )
    if drift:
        with pytest.raises(SchemaError, match="owner policy"):
            _verify_ingestion_receipt_owner_policy(ctx, object())
    else:
        _verify_ingestion_receipt_owner_policy(ctx, object())


@pytest.mark.parametrize("sink", ["media", "notes"])
async def test_postgres_ingestion_sink_receipts_bootstrap_rls_and_crud(pg_restricted_backend, tmp_path, sink):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.ingestion_sink_receipts import IngestionSinkReceipts
    from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    def _open_product(user_id: int):
        if sink == "media":
            return create_media_database(
                client_id=str(user_id),
                db_path=tmp_path / f"media_{user_id}.db",
                backend=pg_restricted_backend,
            )
        return CharactersRAGDB(":memory:", client_id=str(user_id), backend=pg_restricted_backend)

    with scoped_context(user_id=1, is_admin=False):
        owner_db = _open_product(1)
    with scoped_context(user_id=2, is_admin=False):
        other_db = _open_product(2)

    try:
        owner_receipts = IngestionSinkReceipts(owner_db, sink, source_id=42)
        other_receipts = IngestionSinkReceipts(other_db, sink, source_id=42)

        first = {"path": "docs/a.md", "receipt_id": "rec-1", "status": "ok"}
        second = {"path": "docs/a.md", "receipt_id": "rec-2", "status": "updated", "prior": first}

        with scoped_context(user_id=1, is_admin=False):
            with owner_db.transaction() as conn:
                owner_receipts.save(conn, first)
            assert owner_receipts.identities() == [("docs/a.md", "rec-1")]
            assert owner_receipts.load("docs/a.md") == first

            with owner_db.transaction() as conn:
                assert owner_receipts.previous(conn, "docs/a.md") == first
                owner_receipts.save(conn, second)
            assert owner_receipts.identities() == [("docs/a.md", "rec-2")]
            assert owner_receipts.load("docs/a.md") == second

        # Cross-user RLS isolation under forced owner policy (including no admin widening).
        for is_admin in (False, True):
            with scoped_context(user_id=2, is_admin=is_admin):
                assert other_receipts.identities() == []
                with other_db.transaction() as conn:
                    rows = (
                        other_db._fetchall_with_connection(
                            conn,
                            "SELECT owner_user_id, item_path, receipt_id FROM ingestion_sink_receipts WHERE owner_user_id = ?",
                            ("1",),
                        )
                        if sink == "media"
                        else conn.execute(
                            "SELECT owner_user_id, item_path, receipt_id FROM ingestion_sink_receipts WHERE owner_user_id = ?",
                            ("1",),
                        ).fetchall()
                    )
                    assert rows == []

        if sink == "notes":
            with scoped_context(user_id=1, is_admin=False):
                with owner_db.transaction() as conn:
                    owner_receipts.discard_pending(conn, second)
                assert owner_receipts.identities() == [("docs/a.md", "rec-1")]
                with owner_db.transaction() as conn:
                    owner_receipts.discard_pending(conn, first)
                assert owner_receipts.identities() == []
    finally:
        owner_db.close_connection()
        other_db.close_connection()


async def test_rescan_reads_one_history_and_keeps_absent_and_degraded_bindings(runtime, monkeypatch):
    """Exercise a no-op rescan and mixed changes on the real catalog and notes sink."""
    from tldw_Server_API.app.core.Ingestion_Sources import service

    path, catalog, jm = runtime
    other = path.with_name("other.md")
    other.write_text("# Other")
    source = await make_source(catalog, path, "notes")

    async def sync():
        enqueue(jm, source)
        job = acquire(jm)
        await process(jm, job, source)
        return jm.get_job(job["id"])["result"]

    assert (await sync())["created"] == 2
    reads = []
    events = []
    deserialize = service._deserialize_source_item_row
    record = worker.record_ingestion_item_event

    def decode(row):
        reads.append(row["normalized_relative_path"])
        return deserialize(row)

    async def track_event(db, **kwargs):
        events.append((kwargs["item_path"], kwargs["event_type"]))
        return await record(db, **kwargs)

    monkeypatch.setattr(worker, "record_ingestion_item_event", track_event)
    with monkeypatch.context() as watch:
        watch.setattr(service, "_deserialize_source_item_row", decode)
        unchanged = await sync()
    assert reads == ["note.md", "other.md"]
    assert unchanged["unchanged"] == 2 and unchanged["processed"] == 0
    assert not events

    other.unlink()
    assert (await sync())["deleted"] == 1
    async with catalog.transaction() as db:
        first, absent = await list_source_items(db, source_id=source)
    assert not absent["present_in_source"]
    other.write_text("# Other")
    scan = worker._load_current_source_snapshot

    async def partial_scan(**kwargs):
        items, failures = await scan(**kwargs)
        items.pop(path.name)
        failures[path.name] = {"error": "extraction failed"}
        return items, failures

    monkeypatch.setattr(worker, "_load_current_source_snapshot", partial_scan)
    events.clear()
    mixed = await sync()
    assert (mixed["created"], mixed["deleted"], mixed["degraded_items"]) == (1, 0, 1)
    assert events == [("other.md", "created"), ("note.md", "ingestion_failed")]
    async with catalog.transaction() as db:
        degraded, recovered = await list_source_items(db, source_id=source)
    assert degraded["sync_status"] == "degraded_ingestion_error"
    assert degraded["binding"] == first["binding"]
    assert degraded["content_hash"] == first["content_hash"]
    assert recovered["present_in_source"] and recovered["binding"]["note_id"]
