"""Real owner-scoped eligibility and resource lifetime for public output purges."""

import asyncio
from configparser import ConfigParser
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import outputs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management import Collections_DB as collections
from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Watchlists.output_policy import purge_expired_outputs
from tldw_Server_API.app.services import outputs_purge_scheduler as scheduler
from tldw_Server_API.app.services.outputs_service import find_outputs_to_purge


@pytest.fixture(params=["sqlite", "postgres"])
def owner_db(request, monkeypatch, tmp_path):
    def output_dir(user_id):
        path = tmp_path / str(user_id)
        path.mkdir(exist_ok=True)
        return path

    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", output_dir)
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        # The pool resets session state on return. Set the libpq startup default for every new connection.
        monkeypatch.setenv("PGTZ", "America/Los_Angeles")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield CollectionsDatabase.from_backend(41, backend)
    finally:
        if backend.backend_type == BackendType.SQLITE:
            reset_managed_sqlite_backends(backends=[backend])
        else:
            backend.get_pool().close_all()


def _artifact(db, title, *, retention=None, deleted_at=None):
    row = db.create_output_artifact(
        type_="summary",
        title=title,
        format_="md",
        storage_path=f"{title}.md",
        retention_until=retention,
    )
    if deleted_at is not None:
        db.backend.execute(
            "UPDATE outputs SET deleted = TRUE, deleted_at = ? WHERE user_id = ? AND id = ?",
            (deleted_at, db.user_id, row.id),
        )
    return row.id


def test_selector_compares_instants_at_inclusive_boundaries_for_one_owner(owner_db, monkeypatch):
    db = owner_db
    now = "2026-05-04T00:00:00.123456Z"
    due = {
        _artifact(db, "retained", retention="2026-05-04T02:00:00.123455+02:00"): "retained.md",
        _artifact(db, "compact-offset", retention="2026-05-04T01:30:00.123456+0130"): "compact-offset.md",
        _artifact(db, "fraction", retention=" 2026-05-04T00:00:00.123456789Z "): "fraction.md",
        _artifact(db, "date-only", retention="2026-05-04"): "date-only.md",
        _artifact(db, "at-retention", retention="2026-05-03T20:00:00.123456-04:00"): "at-retention.md",
    }
    at_grace = _artifact(db, "at-grace", deleted_at="2026-05-02 00:00:00.123456")
    both = _artifact(db, "both", retention=now, deleted_at="2026-04-01T00:00:00Z")
    _artifact(db, "future", retention="2026-05-03T20:00:00.123457-04:00")
    within_grace = _artifact(db, "within-grace", deleted_at="2026-05-02T02:00:00.123457+02:00")
    _artifact(db, "no-deadline")
    _artifact(db, "malformed-retention", retention="0000-invalid")
    _artifact(db, "malformed-deletion", deleted_at="0000-invalid")
    _artifact(db, "invalid-calendar", retention="2026-02-30")
    _artifact(db, "time-only", retention="10:00:00")
    _artifact(db, "relative", retention="today")
    _artifact(CollectionsDatabase.from_backend(42, db.backend), "other-owner", retention=now, deleted_at=now)
    zones = set()
    if db.backend_type == BackendType.POSTGRESQL:
        pool = db.backend.get_pool()
        checkout = pool.get_connection

        def observe_checkout():
            conn = checkout()
            zones.add(conn.execute("SELECT current_setting('TimeZone') AS zone").fetchone()["zone"])
            return conn

        monkeypatch.setattr(pool, "get_connection", observe_checkout)

    deleted = {at_grace: "at-grace.md", both: "both.md"}
    assert find_outputs_to_purge(db, now, 2, True) == due | deleted  # nosec B101
    assert find_outputs_to_purge(db, now, 2, False) == deleted  # nosec B101
    assert find_outputs_to_purge(db, now, 10**15, False) == {}  # nosec B101
    assert find_outputs_to_purge(db, now, -(10**15), False) == deleted | {within_grace: "within-grace.md"}  # nosec B101
    assert find_outputs_to_purge(db, now, 3, False) == {both: "both.md"}  # nosec B101
    assert find_outputs_to_purge(db, now, 1, False) == deleted | {within_grace: "within-grace.md"}  # nosec B101
    if db.backend_type == BackendType.POSTGRESQL:
        assert zones == {"America/Los_Angeles"}  # nosec B101


def _outputs_client(db):
    app = FastAPI()
    app.include_router(outputs.router, prefix="/api/v1")
    app.dependency_overrides[outputs.get_request_user] = lambda: User(id=41, username="reader", is_active=True)
    app.dependency_overrides[outputs.get_collections_db_for_user] = lambda: db
    return TestClient(app)


def test_public_iso_spellings_share_one_retention_and_grace_policy(owner_db, monkeypatch):
    now = "2026-05-01T17:00:00Z"
    monkeypatch.setattr(collections, "_utcnow_iso", lambda: now)
    due = {}
    with _outputs_client(owner_db) as client:
        for name, iso in {
            "minute-offset": "2026-05-01T11:30-05:30",
            "minute-space": "2026-05-01 17:00",
            "hour": "2026-05-01T17Z",
            "comma": "2026-05-01T17:00:00,000000Z",
            "lower-t": "2026-05-01t17:00:00+00:00",
            "lower-z": "2026-05-01T17:00:00z",
            "basic": "20260501T170000Z",
            "week-date": "2026-W18-5T17:00:00Z",
            "historical-offset": "2026-05-01T17:00:40+00:00:40",
            "end-of-day": "2026-04-30T24:00:00Z",
        }.items():
            output_id = _artifact(owner_db, name)
            response = client.patch(f"/api/v1/outputs/{output_id}", json={"retention_until": iso})
            assert response.status_code == 200, response.text  # nosec B101
            due[output_id] = f"{name}.md"
    grace = _artifact(owner_db, "reduced-grace", deleted_at="2026-04-01T11:30-05:30")
    future = _artifact(owner_db, "future-minute", retention="2026-05-01T11:31-05:30")
    malformed = _artifact(owner_db, "malformed", retention="2026-04-31T17:00Z")
    assert find_outputs_to_purge(owner_db, now, 30, True) == due | {grace: "reduced-grace.md"}  # nosec B101
    assert find_outputs_to_purge(owner_db, now, 30, False) == {grace: "reduced-grace.md"}  # nosec B101
    assert purge_expired_outputs(owner_db) == len(due) + 1  # nosec B101
    assert owner_db.get_output_artifact(future).title == "future-minute"  # nosec B101
    assert owner_db.get_output_artifact(malformed).title == "malformed"  # nosec B101


def test_watchlists_scans_bounded_pages_and_preserves_an_updated_deadline(owner_db, monkeypatch):
    db = owner_db
    now = "2026-05-01T17:00:00Z"
    monkeypatch.setattr(collections, "_utcnow_iso", lambda: now)
    # The first 250 plausible rows are still in grace. Due records span two later
    # pages, and distant, unambiguously future local dates need no application read.
    deadlines = ["2026-05-01T17:00:01Z"] * 260 + [now] * 260 + ["2035-01-01T00:00:00Z"] * 260
    db.backend.execute_many(
        "INSERT INTO outputs (user_id, type, title, format, storage_path, created_at, retention_until) "
        "VALUES (?, 'summary', ?, 'md', ?, ?, ?)",
        [(db.user_id, f"page-{i}", f"page-{i}.md", now, deadline) for i, deadline in enumerate(deadlines)],
    )
    execute = db.backend.execute
    reads = []
    extended = None

    def observe(query, params=(), **kwargs):
        nonlocal extended
        if query.startswith("DELETE FROM outputs") and extended is None:
            row = execute("SELECT id FROM outputs WHERE storage_path = ?", ("page-260.md",), **kwargs).first
            extended = row["id"]
            execute("UPDATE outputs SET retention_until = ? WHERE id = ?", ("2031-03-01", extended), **kwargs)
        result = execute(query, params, **kwargs)
        if query.startswith("SELECT id, storage_path") and "retention_until AS deadline" in query:
            reads.append([row["deadline"] for row in result.rows])
        return result

    monkeypatch.setattr(db.backend, "execute", observe)
    assert purge_expired_outputs(db) == 259  # nosec B101
    assert [len(page) for page in reads] == [250, 250, 20]  # nosec B101
    assert all(not value.startswith("2035") for page in reads for value in page)  # nosec B101
    assert db.get_output_artifact(extended).storage_path == "page-260.md"  # nosec B101


@pytest.mark.parametrize("delete_files", [False, True])
def test_mounted_purge_preserves_other_owners_and_honours_inclusion_and_files(owner_db, delete_files):
    db = owner_db
    past = "2021-05-01T12:00:00+11:00"
    aged = _artifact(db, "aged", deleted_at=past)
    expired = _artifact(db, "expired", retention=past)
    other = CollectionsDatabase.from_backend(42, db.backend)
    foreign = _artifact(other, "aged", deleted_at=past)
    for owner in (db, other):
        (DatabasePaths.get_user_outputs_dir(owner.user_id) / "aged.md").write_bytes(b"document")
    with _outputs_client(db) as client:
        reply = client.post("/api/v1/outputs/purge", json={"include_retention": False, "delete_files": delete_files})
        assert reply.status_code == 200  # nosec B101
        assert reply.json() == {"removed": 1, "files_deleted": int(delete_files)}  # nosec B101
        assert db.get_output_artifact(expired).title == "expired"  # nosec B101
        with pytest.raises(KeyError):
            db.get_output_artifact(aged, include_deleted=True)
        assert (DatabasePaths.get_user_outputs_dir(41) / "aged.md").exists() is not delete_files  # nosec B101
        assert (DatabasePaths.get_user_outputs_dir(42) / "aged.md").read_bytes() == b"document"  # nosec B101
        assert other.get_output_artifact(foreign, include_deleted=True).title == "aged"  # nosec B101
        assert client.post("/api/v1/outputs/purge").json() == {"removed": 1, "files_deleted": 0}  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_files", [False, True])
async def test_scheduled_purge_marks_real_tts_history_between_optional_file_and_row_removal(
    owner_db,
    delete_files,
    tmp_path,
    monkeypatch,
):
    db = owner_db
    output_id = _artifact(db, "speech", deleted_at=datetime.now(timezone.utc).isoformat())
    path = DatabasePaths.get_user_outputs_dir(db.user_id) / "speech.md"
    path.write_bytes(b"speech")
    history_path = tmp_path / "tts.db"
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda user_id: history_path)
    with scheduler.managed_media_database("seed-tts", db_path=str(history_path)) as media:
        history = media.create_tts_history_entry(
            user_id=db.user_id, text_hash="spoken", output_id=output_id, status="success"
        )
    original_mark = MediaDatabase.mark_tts_history_artifacts_deleted_for_output
    observed = []

    def record_order(media, **kwargs):
        observed.append((path.exists(), db.get_output_artifact(output_id, include_deleted=True).id))
        return original_mark(media, **kwargs)

    monkeypatch.setattr(MediaDatabase, "mark_tts_history_artifacts_deleted_for_output", record_order)
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", lambda user_id: CollectionsDatabase.from_backend(user_id, db.backend)
    )
    assert await scheduler._purge_for_user(41, delete_files, 3) == (0, 0)  # nosec B101
    db.backend.execute(
        "UPDATE outputs SET deleted_at = ? WHERE id = ?",
        ((datetime.now(timezone.utc) - timedelta(days=2)).isoformat(), output_id),
    )
    assert await scheduler._purge_for_user(41, delete_files, 1) == (1, int(delete_files))  # nosec B101
    assert observed == [(not delete_files, output_id)]  # nosec B101
    with pytest.raises(KeyError):
        db.get_output_artifact(output_id, include_deleted=True)
    with scheduler.managed_media_database("read-tts", db_path=str(history_path)) as media:
        row = media.get_tts_history_entry(user_id=db.user_id, history_id=history)
    assert row["output_id"] is None and row["artifact_deleted_at"]  # nosec B101
    assert db.backend.execute("SELECT 1 AS alive").first["alive"] == 1  # nosec B101


def test_watchlists_read_time_purge_observes_the_same_offsets_and_policy(owner_db, monkeypatch):
    now = "2026-05-04T00:00:00.123456+00:00"
    monkeypatch.setattr(collections, "_utcnow_iso", lambda: now)
    _artifact(owner_db, "expired", retention="2026-05-04T05:00:00.123456+05:00")
    _artifact(owner_db, "expired-grace", deleted_at="2026-04-04T05:00:00.123456+05:00")
    future = _artifact(owner_db, "future", retention="2026-05-03T20:00:00.123457-04:00")
    assert purge_expired_outputs(owner_db) == 2  # nosec B101
    assert owner_db.get_output_artifact(future).title == "future"  # nosec B101


@pytest.mark.asyncio
async def test_owned_sqlite_handles_are_balanced_on_empty_failed_and_cancelled_sweeps(monkeypatch, tmp_path, request):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(collections, "load_comprehensive_config", ConfigParser)
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda uid: tmp_path / f"{uid}.db")
    acquire = CollectionsDatabase.for_user
    release = collections.release_managed_backend
    acquired = []
    released = []
    pending = {}
    request.addfinalizer(lambda: reset_managed_sqlite_backends(backends=[db.backend for db in acquired]))

    def record_acquire(user_id):
        db = acquire(user_id)
        acquired.append(db)
        if user_id in pending:
            execute = db.backend.execute

            def fail_read(query, *args, **kwargs):
                if "FROM outputs WHERE" in query and query.startswith("SELECT"):
                    raise pending[user_id]
                return execute(query, *args, **kwargs)

            monkeypatch.setattr(db.backend, "execute", fail_read)
        return db

    def record_release(backend):
        released.append(backend)
        return release(backend)

    monkeypatch.setattr(CollectionsDatabase, "for_user", record_acquire)
    monkeypatch.setattr(collections, "release_managed_backend", record_release)
    pending[42] = RuntimeError("selection unavailable")
    monkeypatch.setenv("OUTPUTS_PURGE_ENABLED", "true")
    monkeypatch.setattr(scheduler, "_enumerate_user_ids", lambda: [41, 42, 43])

    # Bound the run independently of successful acquisitions so a failed open cannot spin.
    sleeps = 0

    async def stop_after_two_sweeps(_interval):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 3:  # Initial delay, then one delay after each sweep.
            raise asyncio.CancelledError

    monkeypatch.setattr(scheduler.asyncio, "sleep", stop_after_two_sweeps)
    task = await scheduler.start_outputs_purge_scheduler()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(acquired) == 6
    pending[44] = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await scheduler._purge_for_user(44, False, 30)

    class UnexpectedStoreFailure(Exception):
        pass

    pending[45] = UnexpectedStoreFailure()
    with pytest.raises(UnexpectedStoreFailure):
        await scheduler._purge_for_user(45, False, 30)
    assert released == [db.backend for db in acquired]  # nosec B101
    assert all(not db._owns_backend for db in acquired)  # nosec B101


@pytest.mark.asyncio
async def test_real_shared_postgres_pool_survives_scheduled_failure_and_cancellation(pg_database_config, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(collections, "load_comprehensive_config", lambda: None)
    monkeypatch.setattr(collections, "get_content_backend", lambda parser: backend)
    try:
        with CollectionsDatabase.for_user(42) as reader:
            execute = backend.execute
            failure = RuntimeError("read unavailable")

            def fail_candidate_query(query, *args, **kwargs):
                if query.startswith("SELECT id, storage_path") and "FROM outputs WHERE" in query:
                    raise failure
                return execute(query, *args, **kwargs)

            monkeypatch.setattr(backend, "execute", fail_candidate_query)
            assert await scheduler._purge_for_user(41, False, 30) == (0, 0)  # nosec B101
            failure = asyncio.CancelledError()
            with pytest.raises(asyncio.CancelledError):
                await scheduler._purge_for_user(41, False, 30)
            assert _artifact(reader, "still-in-service") > 0  # nosec B101
    finally:
        backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("scheduled", [False, True])
async def test_purge_streams_bounded_pages_and_resumes_partial_failures(owner_db, monkeypatch, tmp_path, scheduled):
    """Both entry points must start work before exhausting the scans, even on retry."""
    import sqlite3

    from tldw_Server_API.app.core.DB_Management import output_purge

    db = owner_db
    other = CollectionsDatabase.from_backend(42, db.backend)
    past = "2020-01-01"
    foreign = _artifact(other, "foreign", retention=past)
    future = _artifact(db, "future", retention="2099-01-01")
    ids = [
        _artifact(db, f"due-{n}", retention=past if n % 3 != 1 else None, deleted_at=past if n % 3 else None)
        for n in range(27)
    ]
    folder = DatabasePaths.get_user_outputs_dir(41)
    for n in range(len(ids)):
        (folder / f"due-{n}.md").write_bytes(b"data")
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda uid: tmp_path / "absent.db")
    monkeypatch.setattr(CollectionsDatabase, "for_user", lambda uid: CollectionsDatabase.from_backend(uid, db.backend))
    monkeypatch.setattr(CollectionsDatabase, "OUTPUT_PURGE_PAGE_SIZE", 5, raising=False)
    if db.backend_type == BackendType.SQLITE:
        pool = db.backend.get_pool()
        acquire = pool.get_connection

        def limited_connection():
            conn = acquire()
            conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 10)
            return conn

        monkeypatch.setattr(pool, "get_connection", limited_connection)

    execute = db.backend.execute
    finish = output_purge.finish
    reads = []
    attempts = []
    failures = set(ids[::2])

    def observe(query, params=(), *args, **kwargs):
        assert len(params or ()) <= 10
        result = execute(query, params, *args, **kwargs)
        if " AS deadline FROM outputs" in query or "purge_state IS NOT NULL ORDER BY id" in query:
            reads.append(len(result.rows))
        return result

    def try_finish(db, output_id, state):
        attempts.append((output_id, sum(reads)))
        if output_id in failures:
            raise RuntimeError("interrupted row removal")
        return finish(db, output_id, state)

    async def sweep():
        if scheduled:
            return await scheduler._purge_for_user(41, True, 30)
        with _outputs_client(db) as client:
            response = client.post("/api/v1/outputs/purge", json={"delete_files": True})
            assert response.status_code == 200
            return response.json()["removed"], response.json()["files_deleted"]

    monkeypatch.setattr(db.backend, "execute", observe)
    monkeypatch.setattr(output_purge, "finish", try_finish)
    assert await sweep() == (len(ids) - len(failures), len(ids))
    assert max(reads) <= 5 and attempts[0][1] <= 10
    assert sorted(i for i, _ in attempts) == ids
    assert not list(folder.glob("due-*.md"))
    remaining = sorted(failures)
    failures.clear()
    reads.clear()
    attempts.clear()
    assert await sweep() == (len(remaining), 0)
    assert max(reads) <= 5 and attempts[0][1] <= 5
    assert sorted(i for i, _ in attempts) == remaining
    assert await sweep() == (0, 0)
    assert other.get_output_artifact(foreign).title == "foreign"
    assert db.get_output_artifact(future).title == "future"
