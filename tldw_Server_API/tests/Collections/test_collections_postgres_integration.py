from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]


def _pg_backend(db_name: str):
    return DatabaseBackendFactory.create_backend(
        DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            pg_host=os.getenv("TEST_DB_HOST", "localhost"),
            pg_port=int(os.getenv("TEST_DB_PORT", "5432")),
            pg_database=db_name,
            pg_user=os.getenv("TEST_DB_USER", "tldw_user"),
            pg_password=os.getenv("TEST_DB_PASSWORD", "TestPassword123!"),
            pg_sslmode=os.getenv("TEST_DB_SSLMODE", "prefer"),
        )
    )


@pytest.fixture(params=["sqlite", "postgres"])
def historical_backend(request, monkeypatch, tmp_path):
    """Give the migration a private native database without an existing Collections adapter."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    if request.param == "postgres":
        _, db_name = request.getfixturevalue("isolated_test_environment")
        backend = _pg_backend(db_name)
    else:
        backend = DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "historical.db"))
        )
    try:
        yield backend
    finally:
        backend.get_pool().close_all()


def _seed_historical_tables(backend, shape):
    """Represent the original row layout and independently interrupted additive upgrades."""
    primary_key = "BIGSERIAL" if backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
    backend.create_tables(
        f"""
        CREATE TABLE file_artifacts (
            id {primary_key} PRIMARY KEY, user_id TEXT NOT NULL, file_type TEXT NOT NULL, title TEXT NOT NULL,
            structured_json TEXT NOT NULL, validation_json TEXT NOT NULL, metadata_json TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE content_items (
            id {primary_key} PRIMARY KEY, user_id TEXT NOT NULL, origin TEXT NOT NULL, url TEXT, canonical_url TEXT,
            domain TEXT, title TEXT, summary TEXT, content_hash TEXT, word_count INTEGER, published_at TEXT,
            status TEXT, favorite INTEGER NOT NULL DEFAULT 0, metadata_json TEXT, media_id BIGINT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        """
    )
    for row_id, owner in ((71, "alice"), (72, "bob")):
        backend.execute(
            "INSERT INTO file_artifacts (id, user_id, file_type, title, structured_json, validation_json, "
            "created_at, updated_at) VALUES (?, ?, 'table', ?, '[[1]]', '{}', 'before', 'before')",
            (row_id, owner, f"{owner} artifact"),
        )
        backend.execute(
            "INSERT INTO content_items (id, user_id, origin, title, created_at, updated_at) "
            "VALUES (?, ?, 'reading', ?, 'before', 'before')",
            (row_id, owner, f"{owner} article"),
        )
    if shape != "original":
        backend.create_tables(
            """
            ALTER TABLE file_artifacts ADD COLUMN export_status TEXT NOT NULL DEFAULT 'none';
            ALTER TABLE file_artifacts ADD COLUMN deleted_at TEXT;
            ALTER TABLE file_artifacts ADD COLUMN retention_until TEXT;
            CREATE INDEX idx_file_artifacts_export_status ON file_artifacts(export_status);
            ALTER TABLE content_items ADD COLUMN job_id BIGINT;
            CREATE INDEX idx_content_items_job ON content_items(job_id);
            """
        )
        backend.execute("UPDATE file_artifacts SET export_status = 'ready' WHERE id = ?", (71,))
        backend.execute("UPDATE content_items SET job_id = ? WHERE id = ?", (41, 71))
        if shape == "missing_run":
            backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_expires_at TEXT")
        else:
            backend.execute("ALTER TABLE content_items ADD COLUMN run_id BIGINT")


@pytest.mark.parametrize("shape", ["original", "missing_expiry", "missing_run"])
def test_historical_artifact_and_content_bootstrap(historical_backend, shape):
    """Upgrade twice and verify preserved data, owner visibility, canonical fields and usable indexes."""
    backend = historical_backend
    _seed_historical_tables(backend, shape)
    db = CollectionsDatabase.from_backend(user_id="alice", backend=backend)
    db.ensure_schema()
    reopened = CollectionsDatabase.from_backend(user_id="alice", backend=backend)
    artifact = reopened.get_file_artifact(71)
    item = reopened.get_content_item(71)
    assert (artifact.title, artifact.structured_json, artifact.updated_at) == ("alice artifact", "[[1]]", "before")  # nosec B101
    assert artifact.export_status == ("none" if shape == "original" else "ready")  # nosec B101
    assert item.title == "alice article" and item.updated_at == "before"  # nosec B101
    assert item.job_id == (None if shape == "original" else 41)  # nosec B101
    with pytest.raises(KeyError):
        reopened.get_file_artifact(72)
    with pytest.raises(KeyError):
        reopened.get_content_item(72)
    other = CollectionsDatabase.from_backend(user_id="bob", backend=backend)
    assert (other.get_file_artifact(72).title, other.get_content_item(72).title) == ("bob artifact", "bob article")  # nosec B101
    assert backend.table_exists("audio_studio_idempotency_keys") and backend.table_exists("quick_ingest_plan_attempts")  # nosec B101

    large_id = 2**31 + 7
    created = reopened.upsert_content_item(
        origin="reading",
        origin_id=large_id,
        url=None,
        canonical_url=None,
        domain=None,
        title="New",
        summary=None,
        content_hash="post-upgrade",
        word_count=None,
        published_at=None,
        job_id=large_id,
        run_id=large_id,
        source_id=large_id,
    )
    assert (created.origin_id, created.job_id, created.run_id, created.source_id) == (large_id,) * 4  # nosec B101
    if backend.backend_type == BackendType.POSTGRESQL:
        indexes = backend.execute(
            "SELECT indexname AS name, indexdef AS sql FROM pg_indexes WHERE schemaname = 'public'"
        )
    else:
        indexes = backend.execute("SELECT name, sql FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL")
    definitions = {row["name"]: row["sql"] for row in indexes}
    for table, suffix, column in (
        ("file_artifacts", "export_status", "export_status"),
        ("file_artifacts", "retention_until", "retention_until"),
        ("file_artifacts", "deleted_at", "deleted_at"),
        ("file_artifacts", "export_expires_at", "export_expires_at"),
        ("content_items", "job", "job_id"),
        ("content_items", "run", "run_id"),
    ):
        assert f"({column})" in definitions[f"idx_{table}_{suffix}"]  # nosec B101


def test_interrupted_historical_collections_bootstrap_retries(historical_backend, monkeypatch):
    """A failed additive migration must leave existing rows and allow the next constructor to finish."""
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    backend = historical_backend
    _seed_historical_tables(backend, "original")
    execute = backend.execute

    def interrupt(query, *args, **kwargs):
        if query.startswith("ALTER TABLE content_items ADD COLUMN run_id"):
            raise DatabaseError("fixture interruption during upgrade")
        return execute(query, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", interrupt)
        with pytest.raises(DatabaseError, match="fixture interruption"):
            CollectionsDatabase.from_backend("alice", backend)
    recovered = CollectionsDatabase.from_backend("alice", backend)
    assert recovered.get_content_item(71).title == "alice article"  # nosec B101
    assert recovered.get_file_artifact(71).structured_json == "[[1]]"  # nosec B101


@pytest.mark.asyncio
async def test_reminder_delivery_locks_edits_and_rolls_back_on_each_backend(historical_backend, monkeypatch):
    """A concurrent edit cannot commit between delivery's precheck and parent write."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.Reminders.reminder_jobs import handle_reminder_job

    db = CollectionsDatabase.from_backend("1", historical_backend)
    slot = "2026-02-01T12:00:00+00:00"
    replacement = "2026-02-02T12:00:00+00:00"
    task_id = db.create_reminder_task(title="Review", body=None, schedule_kind="one_time",
                                      run_at=slot, cron=None, timezone="UTC")
    db.update_reminder_task(task_id, {"last_status": "queued", "last_run_at": slot})
    job = {"id": 4, "owner_user_id": 1, "payload": {"task_id": task_id, "scheduled_for": slot}}
    inserting = Event()
    interrupted = Event()
    publish = db.create_user_notification

    def pause_after_insert(**kwargs):
        publish(**kwargs)
        inserting.set()
        assert interrupted.wait(10)
        raise RuntimeError("crash after insertion")

    def deliver():
        return asyncio.run(handle_reminder_job(job, collections_db=db))

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(db, "create_user_notification", pause_after_insert)
        delivery = pool.submit(deliver)
        try:
            assert inserting.wait(10)
            with pytest.raises(DatabaseError):
                if historical_backend.backend_type == BackendType.POSTGRESQL:
                    with db.transaction() as conn:
                        historical_backend.execute("SET LOCAL lock_timeout = '100ms'", connection=conn)
                        historical_backend.execute(
                            "UPDATE reminder_tasks SET run_at = ? WHERE id = ?", (replacement, task_id),
                            connection=conn,
                        )
                else:
                    historical_backend.execute("PRAGMA busy_timeout = 100")
                    db.update_reminder_task(task_id, {"run_at": replacement})
        finally:
            interrupted.set()
        with pytest.raises(RuntimeError, match="crash after insertion"):
            delivery.result(timeout=10)
    assert db.list_user_notifications() == []
    assert db.get_reminder_task(task_id).last_status == "queued"
    db.update_reminder_task(task_id, {"run_at": replacement, "next_run_at": replacement})
    assert (await handle_reminder_job(job, collections_db=db))["status"] == "skipped"
    assert db.get_reminder_task(task_id).enabled
    assert db.get_reminder_task(task_id).next_run_at == replacement


def test_reading_highlight_unicode_literal_pages(historical_backend, monkeypatch):
    """Match across quote and note before paging, independent of database locale."""
    db = CollectionsDatabase.from_backend(user_id="1", backend=historical_backend)
    item = db.upsert_content_item(
        origin="reading",
        url="https://example.com/unicode",
        canonical_url=None,
        domain=None,
        title="Café",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
    )
    ids = []
    for quote, color in (("ÉTUDE%_", None), ("étude%_", "blue"), ("étudeXY", "yellow"), ("Étude%_", "yellow")):
        row = db.create_highlight(
            item_id=item.id,
            quote=quote,
            note="ÅNGSTRÖM",
            color=color,
            start_offset=None,
            end_offset=None,
        )
        ids.append(row.id)

    reads = []
    execute = historical_backend.execute

    def measure(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        if "reading_highlights" in query:
            reads.append(len(result.rows))
        return result

    monkeypatch.setattr(historical_backend, "execute", measure)
    for page, expected in enumerate(([ids[0]], [ids[-1]], []), start=1):
        rows, total = db.list_reading_highlights(page=page, size=1, color="yellow", q="  éTuDe%_ ångström  ")
        assert (total, [row.id for row in rows]) == (2, expected)
    assert reads == [1, 1, 1, 1, 1]
    assert db.list_reading_highlights(q="étude%x") == ([], 0)


def test_collections_postgres_round_trip(request: pytest.FixtureRequest, monkeypatch, tmp_path):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]
    monkeypatch.setenv("USER_DB_BASE_DIR", str((tmp_path / "user_dbs").resolve()))

    backend = _pg_backend(db_name)
    db = CollectionsDatabase.from_backend(user_id="1", backend=backend)

    item = db.upsert_content_item(
        origin="reading",
        url="https://example.com/article",
        canonical_url="https://example.com/article",
        domain="example.com",
        title="Postgres Collections",
        summary="Testing collections on Postgres",
        notes=None,
        content_hash="hash-123",
        word_count=42,
        published_at=None,
        status="saved",
        favorite=True,
        metadata={"source": "test"},
        media_id=None,
        job_id=None,
        run_id=None,
        source_id=None,
        read_at=None,
        tags=["news", "postgres"],
    )
    assert item.id > 0
    assert item.is_new is True

    saved = db.create_highlight(
        item_id=item.id, quote="ÉTUDE%_", note="Bridge", color=None, start_offset=None, end_offset=None
    )
    other = CollectionsDatabase.from_backend(user_id="2", backend=backend)
    with pytest.raises(KeyError):
        other.create_highlight(
            item_id=item.id, quote="ÉTUDE%_", note="Bridge", color="yellow", start_offset=None, end_offset=None
        )
    other_item = other.upsert_content_item(
        origin="reading", url="https://example.com/other", canonical_url=None, domain=None,
        title="Other", summary=None, content_hash=None, word_count=None, published_at=None,
    )
    other.create_highlight(
        item_id=other_item.id, quote="ÉTUDE%_", note="Bridge", color="yellow", start_offset=None, end_offset=None
    )
    rows, total = db.list_reading_highlights(q="étude%_ bridge", color="yellow", size=1)
    assert (total, [(h.id, h.item_title) for h in rows]) == (1, [(saved.id, "Postgres Collections")])
    assert db.list_reading_highlights(q="%x", size=1) == ([], 0)
    assert db.list_reading_highlights(page=2, size=1) == ([], 1)

    tpl = db.create_output_template(
        name="Default Summary",
        type_="summary",
        format_="markdown",
        body="Example body",
        description="test",
        is_default=True,
    )
    assert tpl.id > 0
    assert tpl.is_default is True
    items, total = db.list_output_templates(q="default summary", limit=10, offset=0)
    assert total >= 1
    assert any(item.name == "Default Summary" for item in items)

    expired_at = datetime(2000, 1, 1, tzinfo=timezone.utc).isoformat()
    output = db.create_output_artifact(
        type_="summary",
        title="Expired Output",
        format_="markdown",
        storage_path="expired.md",
        metadata_json=None,
        retention_until=expired_at,
        idempotency_key="postgres-output-v1",
    )
    assert output.id > 0
    replay = db.create_output_artifact(
        type_="summary",
        title="Expired Output",
        format_="markdown",
        storage_path="expired.md",
        metadata_json=None,
        retention_until=expired_at,
        idempotency_key="postgres-output-v1",
    )
    assert replay.id == output.id
    assert replay.idempotency_key == "postgres-output-v1"

    columns = {row["name"] for row in backend.get_table_info("outputs")}
    assert "idempotency_key" in columns
    indexes = {
        row["indexname"]: row["indexdef"]
        for row in backend.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = ?",
            ("outputs",),
        ).rows
    }
    assert "ux_outputs_user_idempotency_active" in indexes
    assert " WHERE " in indexes["ux_outputs_user_idempotency_active"].upper()
    assert "deleted" in indexes["ux_outputs_user_idempotency_active"]
    assert "ux_outputs_user_idempotency" not in indexes

    assert db.delete_output_artifact(output.id) is True
    recreated = db.create_output_artifact(
        type_="summary",
        title="Expired Output",
        format_="markdown",
        storage_path="expired.md",
        metadata_json=None,
        retention_until=expired_at,
        idempotency_key="postgres-output-v1",
    )
    assert recreated.id != output.id
    tombstones = backend.execute(
        "SELECT id FROM outputs WHERE user_id = ? AND idempotency_key = ? AND deleted = TRUE",
        ("1", "postgres-output-v1"),
    ).rows
    assert [int(row["id"]) for row in tombstones] == [output.id]

    purged = db.purge_expired_outputs()
    assert purged >= 1


def test_collections_postgres_backfills_notification_delivery_columns(
    request: pytest.FixtureRequest,
    monkeypatch,
    tmp_path,
):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]
    monkeypatch.setenv("USER_DB_BASE_DIR", str((tmp_path / "user_dbs").resolve()))

    backend = _pg_backend(db_name)
    backend.execute(
        """
        CREATE TABLE user_notifications (
            id BIGSERIAL PRIMARY KEY,
            user_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            severity TEXT NOT NULL,
            source_task_id TEXT,
            source_task_run_id BIGINT,
            source_job_id TEXT,
            source_domain TEXT,
            source_job_type TEXT,
            link_type TEXT,
            link_id TEXT,
            link_url TEXT,
            dedupe_key TEXT,
            retention_until TEXT,
            archived_at TEXT,
            created_at TEXT NOT NULL,
            read_at TEXT,
            dismissed_at TEXT
        )
        """,
        (),
    )

    db = CollectionsDatabase.from_backend(user_id="1", backend=backend)

    columns = {row["name"] for row in backend.get_table_info("user_notifications")}
    assert "snooze_task_id" in columns
    assert "delivery_status" in columns
    assert "delivered_at" in columns

    notification = db.create_user_notification(
        kind="job_completed",
        title="Backfilled notification",
        message="Backfill should preserve defaults",
        severity="info",
    )
    assert notification.delivery_status == "pending"


@pytest.mark.parametrize("engine", ["sqlite", "postgresql"])
def test_competing_partial_reminder_edits_preserve_a_valid_schedule(request, monkeypatch, tmp_path, engine):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    if engine == "postgresql":
        _, db_name = request.getfixturevalue("isolated_test_environment")
        db = CollectionsDatabase.from_backend(user_id="1", backend=_pg_backend(db_name))
    else:
        db = CollectionsDatabase.for_user(user_id=1)
    try:
        task_id = db.create_reminder_task(
            title="Race", body=None, schedule_kind="one_time", run_at="2099-01-01T12:00:00Z",
            cron="0 9 * * *", timezone="UTC",
        )
        ready = Barrier(2)

        def edit(patch):
            ready.wait(timeout=10)
            try:
                db.update_reminder_task(task_id, patch)
            except ValueError as exc:
                assert "cron" in str(exc)  # nosec B101
                return False
            return True

        # Each edit is valid against the initial row. Their combination has no cron.
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(edit, [{"schedule_kind": "recurring"}, {"cron": None}]))
        assert sorted(results) == [False, True]  # nosec B101
        row = db.get_reminder_task(task_id)
        assert (row.schedule_kind, row.cron) in {("one_time", None), ("recurring", "0 9 * * *")}  # nosec B101
    finally:
        db.close()
