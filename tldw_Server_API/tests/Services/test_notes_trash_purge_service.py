"""The Notes Trash retention job (NL-06, decision 28 of #3101).

Notes that stayed in Trash longer than ``NOTES_TRASH_RETENTION_DAYS`` are
deleted permanently, owner by owner, through the shared purge, so Sync v2
devices are told under the #3198 rule. Live notes and recently trashed notes
are never touched, and one owner's failure does not stop the others.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from tldw_Server_API.app.core.config_sections.notes import (
    load_notes_trash_purge_config,
    notes_trash_retention_days,
)
from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.services import notes_trash_purge_service as service

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
LONG_AGO = datetime(2025, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _marker_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The loop records when retention first ran; keep that file out of the repository's Databases."""
    marker = tmp_path / "server" / "notes_trash_retention.json"
    monkeypatch.setattr(service, "_retention_marker_path", lambda: marker)
    return marker


def _db(tmp_path: Path, owner: int) -> CharactersRAGDB:
    return CharactersRAGDB(db_path=str(tmp_path / f"owner-{owner}" / "ChaChaNotes.db"), client_id=str(owner))


def _trashed(db: CharactersRAGDB, title: str, trashed_at: str) -> str:
    note_id = db.add_note(title=title, content=f"{title} body")
    assert db.soft_delete_note(note_id=note_id, expected_version=1) is True
    _stamp(db, note_id, trashed_at)
    return note_id


def _stamp(db: CharactersRAGDB, note_id: str, value: str) -> None:
    with db.transaction() as conn:
        conn.execute("UPDATE notes SET last_modified = ? WHERE id = ?", (value, note_id))


def _owner_pages(owners: list[int]):
    async def page(after_id: int | None, limit: int) -> list[int]:
        remaining = [owner for owner in owners if after_id is None or owner < after_id]
        return remaining[:limit]

    return page


async def _pass(owner_dbs: dict[int, Any], **overrides: Any) -> service.NotesTrashPurgePassResult:
    async def open_owner_db(owner: int) -> Any:
        value = owner_dbs[owner]
        if isinstance(value, Exception):
            raise value
        return value

    options: dict[str, Any] = {
        "now": NOW,
        "retention_days": 30,
        "batch_size": 200,
        "list_owner_page": _owner_pages(sorted(owner_dbs, reverse=True)),
        "open_owner_db": open_owner_db,
        "resolve_sync_service": lambda _owner: None,
        "retention_started_at": LONG_AGO,
    }
    options.update(overrides)
    return await service.run_notes_trash_purge_pass(**options)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_defaults_keep_notes_thirty_days_and_run_daily() -> None:
    config = load_notes_trash_purge_config(env={})

    assert (config.enabled, config.retention_days, config.interval_sec, config.batch_size) == (None, 30, 86400, 200)
    assert config.job_enabled(default=True) is True
    assert config.job_enabled(default=False) is False
    assert notes_trash_retention_days(config) == 30


@pytest.mark.parametrize("days", ["0", "-3"])
def test_zero_or_fewer_retention_days_disables_the_job(days: str) -> None:
    config = load_notes_trash_purge_config(env={"NOTES_TRASH_PURGE_ENABLED": "true", "NOTES_TRASH_RETENTION_DAYS": days})

    assert config.job_enabled(default=True) is False
    assert notes_trash_retention_days(config) is None


def test_the_enabled_flag_overrides_the_default() -> None:
    off = load_notes_trash_purge_config(env={"NOTES_TRASH_PURGE_ENABLED": "false"})
    on = load_notes_trash_purge_config(env={"NOTES_TRASH_PURGE_ENABLED": "1", "NOTES_TRASH_RETENTION_DAYS": "7"})

    assert off.job_enabled(default=True) is False
    assert notes_trash_retention_days(off) is None
    assert on.job_enabled(default=False) is True
    assert notes_trash_retention_days(on) == 7


def test_unparsable_numbers_fall_back_to_defaults_and_batches_stay_bounded() -> None:
    config = load_notes_trash_purge_config(
        env={"NOTES_TRASH_RETENTION_DAYS": "soon", "NOTES_TRASH_PURGE_INTERVAL_SEC": "5", "NOTES_TRASH_PURGE_BATCH": "0"}
    )

    assert (config.retention_days, config.interval_sec, config.batch_size) == (30, 60, 1)


@pytest.mark.asyncio
async def test_the_loop_returns_at_once_when_retention_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTES_TRASH_RETENTION_DAYS", "0")

    async def _unexpected(**_kwargs: Any) -> Any:
        raise AssertionError("a disabled job must not run a pass")

    monkeypatch.setattr(service, "run_notes_trash_purge_pass", _unexpected)

    await asyncio.wait_for(service.run_notes_trash_purge_loop(asyncio.Event()), timeout=2)


# ---------------------------------------------------------------------------
# One pass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_pass_purges_only_notes_in_trash_past_the_cutoff(tmp_path: Path) -> None:
    db = _db(tmp_path, 1)
    expired = _trashed(db, "Expired", "2026-10-01T00:00:00.000Z")
    expired_plain = _trashed(db, "Expired, CURRENT_TIMESTAMP format", "2026-11-09 23:59:59")
    recent = _trashed(db, "Recent", "2026-11-20T00:00:00.000Z")
    live = db.add_note(title="Live", content="old but not in Trash")
    _stamp(db, live, "2025-01-01T00:00:00.000Z")

    result = await _pass({1: db})

    assert (result.owners, result.purged, result.published, result.failed_owners) == (1, 2, 0, 0)
    assert db.get_note_by_id(expired, include_deleted=True) is None
    assert db.get_note_by_id(expired_plain, include_deleted=True) is None
    assert db.get_note_by_id(recent, include_deleted=True) is not None
    assert db.get_note_by_id(live) is not None


@pytest.mark.asyncio
async def test_a_pass_works_through_more_notes_than_one_batch(tmp_path: Path) -> None:
    db = _db(tmp_path, 1)
    expired = [_trashed(db, f"Expired {index}", "2026-01-01T00:00:00.000Z") for index in range(5)]

    result = await _pass({1: db}, batch_size=2)

    assert result.purged == 5
    assert all(db.get_note_by_id(note_id, include_deleted=True) is None for note_id in expired)


@pytest.mark.asyncio
async def test_one_owners_failure_does_not_stop_the_others(tmp_path: Path) -> None:
    first, last = _db(tmp_path, 3), _db(tmp_path, 1)
    first_note = _trashed(first, "Owner 3", "2026-01-01T00:00:00.000Z")
    last_note = _trashed(last, "Owner 1", "2026-01-01T00:00:00.000Z")

    result = await _pass({3: first, 2: RuntimeError("database unavailable"), 1: last})

    assert (result.owners, result.purged, result.failed_owners) == (3, 2, 1)
    assert first.get_note_by_id(first_note, include_deleted=True) is None
    assert last.get_note_by_id(last_note, include_deleted=True) is None


@pytest.mark.asyncio
async def test_an_owner_whose_sync_lookup_fails_is_left_for_the_next_pass(tmp_path: Path) -> None:
    """Purging without knowing whether Sync is active could leave devices holding the note; wait instead."""
    db = _db(tmp_path, 1)
    kept = _trashed(db, "Waits", "2026-01-01T00:00:00.000Z")

    def broken_lookup(_owner: str) -> Any:
        raise RuntimeError("sync storage unavailable")

    result = await _pass({1: db}, resolve_sync_service=broken_lookup)

    assert (result.purged, result.failed_owners) == (0, 1)
    assert db.get_note_by_id(kept, include_deleted=True) is not None


def _fail_purge_of(monkeypatch: pytest.MonkeyPatch, failing_id: str) -> None:
    """The guarded purge of one note raises a database error every time."""
    real = NoteStore.purge_deleted_note

    def purge(self: NoteStore, note_id: str, expected_version: int, **kwargs: Any) -> bool:
        if note_id == failing_id:
            raise CharactersRAGDBError("disk I/O error near 'secret note body'")
        return real(self, note_id, expected_version, **kwargs)

    monkeypatch.setattr(NoteStore, "purge_deleted_note", purge)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [200, 1])
async def test_a_note_whose_purge_fails_does_not_stop_the_later_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    """Candidates come oldest first; a failure at the head used to fail the owner on every pass."""
    db = _db(tmp_path, 1)
    broken = _trashed(db, "Oldest, breaks", "2026-01-01T00:00:00.000Z")
    later = [_trashed(db, f"Later {index}", f"2026-02-0{index + 1}T00:00:00.000Z") for index in range(3)]
    _fail_purge_of(monkeypatch, broken)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), format="{message}", level="WARNING")
    try:
        result = await _pass({1: db}, batch_size=batch_size)
    finally:
        logger.remove(sink)

    assert (result.purged, result.failed_notes, result.failed_owners) == (3, 1, 0)
    assert db.get_note_by_id(broken, include_deleted=True) is not None
    assert all(db.get_note_by_id(note_id, include_deleted=True) is None for note_id in later)
    (logged,) = [message for message in messages if broken in message]
    assert "owner 1" in logged and "CharactersRAGDBError" in logged
    assert "secret note body" not in logged


@pytest.mark.asyncio
async def test_a_pass_counts_and_logs_the_notes_it_skips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A note left in Trash because it changed while it was purged shows in the summary and the log."""
    db = _db(tmp_path, 1)
    changed = _trashed(db, "Changed meanwhile", "2026-01-01T00:00:00.000Z")
    expired = _trashed(db, "Expired", "2026-01-02T00:00:00.000Z")
    real = NoteStore.list_trash_purge_candidates

    def listed_before_the_change(self: NoteStore, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        rows = real(self, *args, **kwargs)
        return [dict(row, version=int(row["version"]) - 1) if row["id"] == changed else row for row in rows]

    monkeypatch.setattr(NoteStore, "list_trash_purge_candidates", listed_before_the_change)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), format="{message}", level="INFO")
    try:
        result = await _pass({1: db})
    finally:
        logger.remove(sink)

    assert (result.purged, result.skipped, result.failed_notes) == (1, 1, 0)
    assert db.get_note_by_id(changed, include_deleted=True) is not None
    assert db.get_note_by_id(expired, include_deleted=True) is None
    (logged,) = [message for message in messages if changed in message]
    assert "owner 1" in logged


@pytest.mark.asyncio
async def test_the_loop_reports_skipped_and_deferred_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = asyncio.Event()

    async def fake_pass(**_kwargs: Any) -> service.NotesTrashPurgePassResult:
        stop.set()
        return service.NotesTrashPurgePassResult(owners=1, purged=0, published=0, failed_owners=0, deferred=2, skipped=3)

    async def _fake_owner_page_source() -> Any:
        return _owner_pages([])

    monkeypatch.setattr(service, "run_notes_trash_purge_pass", fake_pass)
    monkeypatch.setattr(service, "_authnz_owner_page", _fake_owner_page_source)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), format="{message}", level="INFO")
    try:
        await asyncio.wait_for(service.run_notes_trash_purge_loop(stop), timeout=2)
    finally:
        logger.remove(sink)

    (summary,) = [message for message in messages if "purged=" in message]
    assert "deferred=2" in summary and "skipped=3" in summary


class _BrokenSyncService:
    """An active Sync service whose every call fails, as an unreachable Sync database does."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError("sync store unavailable")


@pytest.mark.asyncio
async def test_a_note_is_left_for_the_next_pass_when_sync_fails(tmp_path: Path) -> None:
    """A user's purge goes ahead unpublished (Q8); the unattended job waits instead."""
    db = _db(tmp_path, 1)
    kept = _trashed(db, "Waits for Sync", "2026-01-01T00:00:00.000Z")

    result = await _pass({1: db}, resolve_sync_service=lambda _owner: _BrokenSyncService())

    assert (result.purged, result.deferred, result.failed_notes, result.failed_owners) == (0, 1, 0, 0)
    assert db.get_note_by_id(kept, include_deleted=True) is not None


@pytest.mark.asyncio
async def test_a_note_deferred_past_twice_the_window_is_logged_as_a_warning(tmp_path: Path) -> None:
    """Deferral never purges on its own, so a note stuck well past its window must reach the operator."""
    db = _db(tmp_path, 1)
    overdue = _trashed(db, "Trashed 11 months ago", "2026-01-01T00:00:00.000Z")
    recent = _trashed(db, "Trashed 51 days ago", "2026-10-20T12:00:00.000Z")
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(str(message)), format="{message}", level="WARNING")
    try:
        result = await _pass({1: db}, resolve_sync_service=lambda _owner: _BrokenSyncService())
    finally:
        logger.remove(sink)

    assert (result.purged, result.deferred) == (0, 2)
    assert len([message for message in warnings if overdue in message]) == 1
    assert [message for message in warnings if recent in message] == []
    (logged,) = [message for message in warnings if overdue in message]
    assert "owner 1" in logged


@pytest.mark.asyncio
async def test_a_pass_pages_through_owners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "_OWNER_PAGE_SIZE", 2)
    dbs = {owner: _db(tmp_path, owner) for owner in (5, 4, 3, 2, 1)}
    notes = {owner: _trashed(db, f"Owner {owner}", "2026-01-01T00:00:00.000Z") for owner, db in dbs.items()}

    result = await _pass(dbs)

    assert (result.owners, result.purged) == (5, 5)
    assert all(dbs[owner].get_note_by_id(note_id, include_deleted=True) is None for owner, note_id in notes.items())


@pytest.mark.asyncio
async def test_a_pass_stops_between_notes_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shutdown is checked before every note, so a long Trash does not outlast the worker's stop timeout."""
    db = _db(tmp_path, 1)
    first = _trashed(db, "First", "2026-01-01T00:00:00.000Z")
    second = _trashed(db, "Second", "2026-01-02T00:00:00.000Z")
    stop = asyncio.Event()
    real = NoteStore.purge_deleted_note

    def purge_then_stop(self: NoteStore, note_id: str, expected_version: int, **kwargs: Any) -> bool:
        stop.set()
        return real(self, note_id, expected_version, **kwargs)

    monkeypatch.setattr(NoteStore, "purge_deleted_note", purge_then_stop)

    result = await _pass({1: db}, stop_event=stop)

    assert result.purged == 1
    assert db.get_note_by_id(first, include_deleted=True) is None
    assert db.get_note_by_id(second, include_deleted=True) is not None


@pytest.mark.asyncio
async def test_an_owner_without_a_notes_database_is_passed_over(tmp_path: Path) -> None:
    db = _db(tmp_path, 1)
    note = _trashed(db, "Expired", "2026-01-01T00:00:00.000Z")
    looked_up: list[str] = []

    def lookup(owner: str) -> None:
        looked_up.append(owner)

    result = await _pass({2: None, 1: db}, resolve_sync_service=lookup)

    assert (result.owners, result.purged, result.failed_owners) == (2, 1, 0)
    assert looked_up == ["1"]
    assert db.get_note_by_id(note, include_deleted=True) is None


@pytest.mark.asyncio
async def test_opening_owners_on_sqlite_never_creates_a_notes_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user who never used Notes gets no ChaChaNotes file, no seeded character and no cache slot."""
    from tldw_Server_API.app.core.DB_Management import DB_Manager
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(DB_Manager, "content_db_settings", SimpleNamespace(backend_type=BackendType.SQLITE))
    opened: list[int] = []

    async def provider(user_id: int, client_id: str | None = None) -> str:
        opened.append(user_id)
        return f"db-{user_id}"

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.chacha_db_provider.get_chacha_db_for_user_id", provider
    )
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "ChaChaNotes.db").write_bytes(b"")

    assert await service._open_owner_database(8) is None
    assert await service._open_owner_database(7) == "db-7"
    assert opened == [7]
    assert not (tmp_path / "8").exists()


@pytest.mark.asyncio
async def test_the_loop_retries_on_the_next_pass_when_authnz_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = asyncio.Event()
    attempts: list[int] = []
    passes: list[dict[str, Any]] = []
    waits: list[int] = []

    async def owner_page_source() -> Any:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("AuthNZ database pool is not initialized")
        return _owner_pages([])

    async def fake_pass(**kwargs: Any) -> service.NotesTrashPurgePassResult:
        passes.append(kwargs)
        stop.set()
        return service.NotesTrashPurgePassResult(owners=0, purged=0, published=0, failed_owners=0)

    async def no_wait(_stop: asyncio.Event, seconds: int) -> None:
        waits.append(seconds)

    monkeypatch.setattr(service, "_authnz_owner_page", owner_page_source)
    monkeypatch.setattr(service, "run_notes_trash_purge_pass", fake_pass)
    monkeypatch.setattr(service, "_wait_for_next_pass", no_wait)

    await asyncio.wait_for(service.run_notes_trash_purge_loop(stop), timeout=2)

    assert (len(attempts), len(passes)) == (2, 1)
    assert waits[0] == 86400


# ---------------------------------------------------------------------------
# The grace period after upgrade (owner decision, 2026-12-10)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_notes_already_in_trash_get_the_full_window_from_the_first_pass(
    tmp_path: Path, _marker_in_tmp: Path
) -> None:
    """Upgrading must not purge a Trash that was never on a timer; the window starts at the first pass."""
    db = _db(tmp_path, 1)
    old = _trashed(db, "In Trash 90 days before the upgrade", "2026-09-11T12:00:00.000Z")

    async def pass_at(now: datetime) -> service.NotesTrashPurgePassResult:
        started = service.retention_started_at(now, path=_marker_in_tmp)
        return await _pass({1: db}, now=now, retention_started_at=started)

    first = await pass_at(NOW)
    almost = await pass_at(NOW + timedelta(days=29, hours=23))
    assert (first.purged, almost.purged) == (0, 0)
    assert first.grace_until == NOW + timedelta(days=30)
    assert db.get_note_by_id(old, include_deleted=True) is not None

    after_grace = await pass_at(NOW + timedelta(days=30, hours=1))

    assert (after_grace.purged, after_grace.grace_until) == (1, None)
    assert db.get_note_by_id(old, include_deleted=True) is None


def test_the_first_run_is_recorded_once_and_kept(_marker_in_tmp: Path) -> None:
    assert service.retention_started_at(NOW, path=_marker_in_tmp) == NOW
    assert service.retention_started_at(NOW + timedelta(days=45), path=_marker_in_tmp) == NOW
    assert json.loads(_marker_in_tmp.read_text(encoding="utf-8")) == {"first_enabled_at": NOW.isoformat()}


@pytest.mark.asyncio
async def test_turning_retention_off_and_on_again_keeps_the_first_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each worker start (a restart, or the job enabled again) reuses the recorded date; the grace never restarts."""
    started: list[datetime] = []

    async def fake_pass(**kwargs: Any) -> service.NotesTrashPurgePassResult:
        started.append(kwargs["retention_started_at"])
        stop.set()
        return service.NotesTrashPurgePassResult(owners=0, purged=0, published=0, failed_owners=0)

    async def _fake_owner_page_source() -> Any:
        return _owner_pages([])

    monkeypatch.setattr(service, "run_notes_trash_purge_pass", fake_pass)
    monkeypatch.setattr(service, "_authnz_owner_page", _fake_owner_page_source)
    for _run in range(2):
        stop = asyncio.Event()
        await asyncio.wait_for(service.run_notes_trash_purge_loop(stop), timeout=2)
        await asyncio.sleep(0.01)

    assert len(started) == 2
    assert started[0] == started[1]


def test_the_record_never_appears_half_written(_marker_in_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another process reading while it is written must find either nothing or the whole record."""
    real_fsync = service.os.fsync
    seen_while_writing: list[bool] = []

    def fsync(descriptor: int) -> None:
        seen_while_writing.append(_marker_in_tmp.exists())
        real_fsync(descriptor)

    monkeypatch.setattr(service.os, "fsync", fsync)

    assert service.retention_started_at(NOW, path=_marker_in_tmp) == NOW
    assert seen_while_writing == [False]
    assert json.loads(_marker_in_tmp.read_text(encoding="utf-8")) == {"first_enabled_at": NOW.isoformat()}


def test_a_crash_while_recording_leaves_no_record(_marker_in_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty record would keep retention off for good; a crash leaves nothing, and the next pass records."""
    real_fsync = service.os.fsync

    def crash(_descriptor: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(service.os, "fsync", crash)
    with pytest.raises(OSError, match="disk full"):
        service.retention_started_at(NOW, path=_marker_in_tmp)
    assert list(_marker_in_tmp.parent.iterdir()) == []

    monkeypatch.setattr(service.os, "fsync", real_fsync)
    later = NOW + timedelta(days=1)
    assert service.retention_started_at(later, path=_marker_in_tmp) == later


def test_two_processes_recording_at_once_agree_on_the_first(
    _marker_in_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = NOW - timedelta(minutes=1)
    real_link = service.os.link

    def the_other_process_wins(source: Any, target: Any) -> None:
        monkeypatch.setattr(service.os, "link", real_link)
        assert service.retention_started_at(other, path=_marker_in_tmp) == other
        real_link(source, target)

    monkeypatch.setattr(service.os, "link", the_other_process_wins)

    assert service.retention_started_at(NOW, path=_marker_in_tmp) == other
    assert service.retention_started_at(NOW + timedelta(days=2), path=_marker_in_tmp) == other
    assert [item.name for item in _marker_in_tmp.parent.iterdir()] == [_marker_in_tmp.name]


def test_an_unreadable_record_purges_nothing(_marker_in_tmp: Path) -> None:
    _marker_in_tmp.parent.mkdir(parents=True)
    _marker_in_tmp.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="notes_trash_retention.json"):
        service.retention_started_at(NOW, path=_marker_in_tmp)
    assert _marker_in_tmp.read_text(encoding="utf-8") == "{not json"


@pytest.mark.asyncio
async def test_the_loop_runs_a_pass_and_stops_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTES_TRASH_RETENTION_DAYS", "14")
    monkeypatch.setenv("NOTES_TRASH_PURGE_BATCH", "50")
    stop = asyncio.Event()
    calls: list[dict[str, Any]] = []

    async def _fake_pass(**kwargs: Any) -> service.NotesTrashPurgePassResult:
        calls.append(kwargs)
        stop.set()
        return service.NotesTrashPurgePassResult(owners=0, purged=0, published=0, failed_owners=0)

    async def _fake_owner_page_source() -> Any:
        return _owner_pages([])

    monkeypatch.setattr(service, "run_notes_trash_purge_pass", _fake_pass)
    monkeypatch.setattr(service, "_authnz_owner_page", _fake_owner_page_source)

    await asyncio.wait_for(service.run_notes_trash_purge_loop(stop), timeout=2)

    assert len(calls) == 1
    assert (calls[0]["retention_days"], calls[0]["batch_size"]) == (14, 50)
    assert calls[0]["stop_event"] is stop
