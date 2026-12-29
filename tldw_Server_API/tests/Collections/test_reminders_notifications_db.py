from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
    close_all_backends,
)


pytestmark = pytest.mark.unit


@pytest.fixture()
def collections_db(monkeypatch: pytest.MonkeyPatch) -> CollectionsDatabase:
    base_dir = Path.cwd() / "Databases" / "test_user_dbs_reminders_notifications"
    close_all_backends()
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    db: CollectionsDatabase | None = None
    try:
        db = CollectionsDatabase.for_user(user_id=778)
        yield db
    finally:
        if db is not None:
            db.close()
        close_all_backends()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass
        shutil.rmtree(base_dir, ignore_errors=True)


def test_create_and_list_reminder_task(collections_db: CollectionsDatabase) -> None:
    task_id = collections_db.create_reminder_task(
        title="Ping",
        body="Re-check this thread",
        schedule_kind="one_time",
        run_at="2026-03-01T10:00:00+00:00",
        cron=None,
        timezone=None,
        enabled=True,
    )

    rows = collections_db.list_reminder_tasks()
    assert any(row.id == task_id for row in rows)


def test_notification_unread_mark_read_and_dismiss(collections_db: CollectionsDatabase) -> None:
    n1 = collections_db.create_user_notification(
        kind="reminder_due",
        title="Reminder 1",
        message="Do the thing",
        severity="info",
    )
    n2 = collections_db.create_user_notification(
        kind="job_completed",
        title="Job done",
        message="Background job completed",
        severity="info",
    )

    assert collections_db.count_unread_user_notifications() == 2

    updated = collections_db.mark_user_notifications_read([n1.id])
    assert updated == 1
    assert collections_db.count_unread_user_notifications() == 1

    dismissed = collections_db.dismiss_user_notification(n2.id)
    assert dismissed is True
    assert collections_db.count_unread_user_notifications() == 0

    listed = collections_db.list_user_notifications()
    assert all(row.id != n2.id for row in listed)

    listed_after = collections_db.list_user_notifications_after_id(after_id=0)
    assert all(row.id != n2.id for row in listed_after)


def test_create_user_notification_returns_existing_row_for_duplicate_dedupe_key(
    collections_db: CollectionsDatabase,
) -> None:
    first = collections_db.create_user_notification(
        kind="job_completed",
        title="Job done",
        message="Background job completed",
        severity="info",
        dedupe_key="jobs-event:123",
    )

    second = collections_db.create_user_notification(
        kind="job_completed",
        title="Job done",
        message="Background job completed",
        severity="info",
        dedupe_key="jobs-event:123",
    )

    assert second.id == first.id
    rows = collections_db.list_user_notifications(limit=10, offset=0)
    assert [row.id for row in rows] == [first.id]


def test_notification_preferences_defaults_and_update(collections_db: CollectionsDatabase) -> None:
    prefs = collections_db.get_notification_preferences()
    assert prefs.reminder_enabled is True
    assert prefs.job_completed_enabled is True
    assert prefs.job_failed_enabled is True

    updated = collections_db.update_notification_preferences(
        reminder_enabled=False,
        job_completed_enabled=True,
        job_failed_enabled=False,
    )
    assert updated.reminder_enabled is False
    assert updated.job_completed_enabled is True
    assert updated.job_failed_enabled is False


def test_update_notification_delivery_status_returns_boolean(collections_db: CollectionsDatabase) -> None:
    row = collections_db.create_user_notification(
        kind="job_completed",
        title="Job done",
        message="Background job completed",
        severity="info",
    )

    delivered_at = "2026-03-01T10:00:00+00:00"
    updated = collections_db.update_notification_delivery_status(
        row.id,
        "delivered",
        delivered_at=delivered_at,
    )

    assert updated is True

    refreshed = collections_db.get_user_notification(row.id)
    assert refreshed.delivery_status == "delivered"
    assert refreshed.delivered_at == delivered_at

    missing = collections_db.update_notification_delivery_status(999999, "failed")
    assert missing is False


def test_legacy_notifications_backfill_snooze_column_before_index(tmp_path: Path) -> None:
    close_all_backends()
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    )
    backend.execute(
        """
        CREATE TABLE user_notifications (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            severity TEXT NOT NULL,
            source_task_id TEXT,
            source_task_run_id INTEGER,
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

    try:
        db = CollectionsDatabase.from_backend(user_id="778", backend=backend)

        columns = {row["name"] for row in backend.get_table_info("user_notifications")}
        assert "snooze_task_id" in columns
        assert "delivery_status" in columns
        assert "delivered_at" in columns

        indexes = {row["name"] for row in backend.execute("PRAGMA index_list(user_notifications)", ()).rows}
        assert "idx_user_notifications_user_snooze" in indexes
    finally:
        close_all_backends()


def test_update_notification_delivery_status_can_clear_existing_timestamp(
    collections_db: CollectionsDatabase,
) -> None:
    row = collections_db.create_user_notification(
        kind="job_completed",
        title="Job done",
        message="Background job completed",
        severity="info",
    )

    collections_db.update_notification_delivery_status(
        row.id,
        "delivered",
        delivered_at="2026-03-01T10:00:00+00:00",
    )
    cleared = collections_db.update_notification_delivery_status(
        row.id,
        "pending",
        delivered_at=None,
    )

    assert cleared is True
    refreshed = collections_db.get_user_notification(row.id)
    assert refreshed.delivery_status == "pending"
    assert refreshed.delivered_at is None


def test_prune_user_notifications_archives_and_deletes(collections_db: CollectionsDatabase) -> None:
    row = collections_db.create_user_notification(
        kind="reminder_due",
        title="Reminder 1",
        message="Do the thing",
        severity="info",
    )
    now = datetime.now(timezone.utc)
    collections_db.backend.execute(
        "UPDATE user_notifications SET created_at = ?, read_at = ? WHERE id = ? AND user_id = ?",
        (
            (now - timedelta(days=10)).isoformat(),
            (now - timedelta(days=31)).isoformat(),
            row.id,
            collections_db.user_id,
        ),
    )
    archived, deleted = collections_db.prune_user_notifications(
        retention_days_by_kind={"reminder_due": 90},
        read_dismissed_grace_days=30,
        archive_grace_days=7,
    )
    assert archived == 1
    assert deleted == 0

    collections_db.backend.execute(
        "UPDATE user_notifications SET archived_at = ? WHERE id = ? AND user_id = ?",
        ((now - timedelta(days=8)).isoformat(), row.id, collections_db.user_id),
    )
    archived2, deleted2 = collections_db.prune_user_notifications(
        retention_days_by_kind={"reminder_due": 90},
        read_dismissed_grace_days=30,
        archive_grace_days=7,
    )
    assert archived2 == 0
    assert deleted2 == 1


def test_notification_preferences_omit_or_clear_no_flags(collections_db: CollectionsDatabase) -> None:
    """An empty or null patch preserves explicit false values."""
    db = collections_db
    db.update_notification_preferences(reminder_enabled=False, job_failed_enabled=False)
    db.update_notification_preferences()
    updated = db.update_notification_preferences(reminder_enabled=None, job_completed_enabled=False)
    assert (updated.reminder_enabled, updated.job_completed_enabled, updated.job_failed_enabled) == (
        False,
        False,
        False,
    )


def test_notification_prune_retries_after_a_failed_page(collections_db, monkeypatch):
    """A late failure rolls back that page's archive and delete together."""
    db = collections_db
    backend = db.backend
    backend.execute_many(
        "INSERT INTO user_notifications (user_id, kind, title, message, severity, created_at, archived_at) "
        "VALUES (?, 'old', 'title', 'body', 'info', '2020-01-01', ?)",
        [(db.user_id, archived) for _ in range(600) for archived in (None, "2020-01-01")],
    )
    execute = backend.execute
    deletes = 0

    def fail_second_delete(query, *args, **kwargs):
        nonlocal deletes
        if query.startswith("DELETE FROM user_notifications"):
            deletes += 1
            if deletes == 2:
                raise RuntimeError("interrupted cleanup")
        return execute(query, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", fail_second_delete)
        with pytest.raises(RuntimeError, match="interrupted cleanup"):
            db.prune_user_notifications(now_iso="2026-01-01", retention_days_by_kind={"old": 1})

    archived, deleted = db.prune_user_notifications(now_iso="2026-01-01", retention_days_by_kind={"old": 1})
    assert 0 < archived == deleted < 600
    assert db.count_user_notifications(include_archived=True) == 600


def test_notification_prune_defers_deliveries_after_scan_started(collections_db, monkeypatch):
    """New deliveries wait for the next run, even with immediate expiry."""
    db = collections_db
    backend = db.backend
    insert = (
        "INSERT INTO user_notifications (user_id, kind, title, message, severity, created_at) "
        "VALUES (?, 'old', 'title', 'body', 'info', '2020-01-01')"
    )
    backend.execute_many(insert, [(db.user_id,)] * 300)
    execute = backend.execute
    delivered = False

    def deliver_during_cleanup(query, *args, **kwargs):
        nonlocal delivered
        result = execute(query, *args, **kwargs)
        if not delivered and query.startswith("SELECT id, kind, created_at"):
            execute(insert, (db.user_id,))
            delivered = True
        return result

    monkeypatch.setattr(backend, "execute", deliver_during_cleanup)
    for expected in [(300, 0), (1, 300), (0, 1)]:
        assert (
            db.prune_user_notifications(now_iso="2026-01-01", retention_days_by_kind={"old": 1}, archive_grace_days=0)
            == expected
        )


def test_notification_prune_minimum_write_budget(collections_db: CollectionsDatabase) -> None:
    """Page reads must fit the same three bindings as a single archive update."""
    import sqlite3

    db = collections_db
    db.backend.execute_many(
        "INSERT INTO user_notifications (user_id, kind, title, message, severity, created_at) "
        "VALUES (?, 'old', 'title', 'body', 'info', '2025-01-01')",
        [(db.user_id,)] * 251,
    )
    conn = db.backend.get_pool().get_connection()
    previous = conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 3)
    try:
        assert db.prune_user_notifications(now_iso="2026-01-01", retention_days_by_kind={"old": 1}) == (251, 0)
        assert db.prune_user_notifications(now_iso="2026-02-01") == (0, 251)
    finally:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous)


@pytest.mark.parametrize("archived", [False, True])
def test_notification_prune_rechecks_reused_sqlite_ids(collections_db, monkeypatch, archived):
    """A purge and new delivery can reuse the last ID between the scan and write."""
    db = collections_db
    neighbor = db.create_user_notification(
        kind="reminder_due",
        title="Due",
        message="body",
        severity="info",
        retention_until="2026-01-02",
    )
    old = db.create_user_notification(
        kind="reflection",
        title="Old",
        message="body",
        severity="info",
        link_type="companion_reflection",
        link_id="old",
        retention_until="2025-01-01",
    )
    if archived:
        assert db.prune_user_notifications(now_iso="2025-01-01") == (1, 0)

    execute = db.backend.execute
    replaced = False

    def replace_after_scan(query, *args, **kwargs):
        nonlocal replaced
        result = execute(query, *args, **kwargs)
        if not replaced and query.startswith("SELECT id, kind, created_at"):
            replaced = True
            assert db.delete_user_notifications_by_link(link_type="companion_reflection", link_ids=["old"]) == 1
            fresh = db.create_user_notification(
                kind="job_completed",
                title="New",
                message="body",
                severity="info",
                retention_until="2026-01-01" if archived else None,
            )
            assert fresh.id == old.id
            if archived:
                assert db.prune_user_notifications(now_iso="2026-01-01") == (1, 0)
        return result

    monkeypatch.setattr(db.backend, "execute", replace_after_scan)
    assert db.prune_user_notifications(now_iso="2026-01-02") == (1, 0)
    assert db.get_user_notification(neighbor.id).archived_at == "2026-01-02T00:00:00+00:00"
    row = db.get_user_notification(old.id)
    assert row.title == "New"
    assert row.archived_at == ("2026-01-01T00:00:00+00:00" if archived else None)


def test_notification_prune_skips_page_scan_for_empty_inbox(
    collections_db: CollectionsDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty inbox exits after reading the latest ID without scanning pages."""
    queries: list[str] = []
    execute = collections_db.backend.execute

    def record(query: str, *args, **kwargs):
        queries.append(query)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(collections_db.backend, "execute", record)
    assert collections_db.prune_user_notifications(now_iso="2026-01-01") == (0, 0)
    assert len(queries) == 1
    assert not any(query.startswith("SELECT id, kind, created_at") for query in queries)
