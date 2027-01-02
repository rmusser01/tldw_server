"""Reader decisions must not certify evidence or expand a human review."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.reader_state import ReadCommand, ReaderConflict, ReaderService, SelectionIntent
from tldw_Server_API.app.core.Watchlists.report_evidence import build_report_evidence_snapshot
from tldw_Server_API.tests.Watchlists.test_reader_identity import _entry, _job, _source
from tldw_Server_API.tests.Watchlists.test_watchlist_items_triage_db import _inspected_versions, _make_db

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path: Path) -> WatchlistsDatabase:
    """Enable the reader only after the owner has completed cutover."""
    store = _make_db(tmp_path)
    assert backfill_reader(store, limit=10) == 0
    return store


def test_read_does_not_approve_briefing_evidence(db: WatchlistsDatabase) -> None:
    """Only a human review can remove a queued evidence warning."""
    source = _source(db, "queued")
    job = _job(db, source)
    row = _entry(db, source, job)
    db.update_item_flags(row.id, queued_for_briefing=True)
    item = db.update_item_flags(row.id, is_read=True)
    assert item.is_read and not item.reviewed
    snapshot = build_report_evidence_snapshot(
        watchlist_id=job.watchlist_id,
        job=job,
        run=db.get_run(item.run_id),
        included_items=[item],
        excluded_items=[],
        sources={source.id: source},
        alerts={},
        preset="news",
    )
    warning_codes = {warning["code"] for warning in snapshot["readiness"]["warnings"]}
    assert "unreviewed_queued_items" in warning_codes
    db.update_item_flags(row.id, reviewed=True)
    item = db.update_item_flags(row.id, is_read=False)
    assert item.reviewed and not item.is_read


@pytest.mark.integration
def test_migrated_read_survives_review_removal(tmp_path: Path) -> None:
    """A legacy read seed must survive unreview and a second migration check."""
    store = _make_db(tmp_path)
    source = _source(store, "legacy")
    row = _entry(store, source, _job(store, source))
    store.update_item_flags(row.id, reviewed=True)
    assert backfill_reader(store, limit=10) == 1
    assert backfill_reader(store, limit=10) == 0
    store.update_item_flags(row.id, reviewed=False)
    assert backfill_reader(store, limit=10) == 0
    item = store.get_item(row.id)
    assert item.is_read and not item.reviewed
    assert store.get_item_smart_counts()["unread"] == 0
    assert store.list_items(is_read=True, reviewed=False)[0] == [item]


def test_durable_intent_and_eligibility_history(db: WatchlistsDatabase) -> None:
    """Retrying a command and making another same-value decision have different effects."""
    source = _source(db, "decisions")
    job = _job(db, source)
    row = _entry(db, source, job)
    uid = UUID(row.uid)
    other = _entry(db, source, job)
    service = ReaderService(db)
    intent = SelectionIntent(action="read", origin="source")
    selection = service.freeze_entries([uid, uid], intent)
    assert selection.intent.explicit_ids == selection.target_uids == (uid,)
    command = ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action="read")
    result = service.apply(command)
    first = db.get_item(row.id)
    assert first.is_read and not first.reviewed and first.read_origin == "manual"
    assert result.changed == (uid,)
    assert not db.get_item(other.id).is_read
    reopened = ReaderService(WatchlistsDatabase(db.user_id, backend=db.backend))
    assert reopened.apply(command) == result
    assert db.get_item(row.id).read_version == first.read_version
    second = reopened.freeze_entries([uid], intent)
    with pytest.raises(ReaderConflict):
        reopened.apply(command.model_copy(update={"selection_id": second.selection_id}))
    with pytest.raises(ReaderConflict):
        reopened.apply(command.model_copy(update={"action": "read_and_review"}))
    assert not db.get_item(row.id).reviewed
    second_command = ReadCommand(operation_id=uuid4(), selection_id=second.selection_id, action="read")
    assert reopened.apply(second_command).unchanged == (uid,)
    assert db.get_item(row.id).read_version > first.read_version
    db.update_item_flags(row.id, is_read=False)
    assert not reopened.shared_read_at(uid, row.arrival_seq)
    assert reopened.shared_read_at(uid, second.frozen_seq)
    assert not reopened.shared_read_at(uid, db.get_item(row.id).read_version)


def test_selection_cannot_change_action_or_scope(db: WatchlistsDatabase) -> None:
    """Reject client-supplied expansion, unsupported contexts and token substitution."""
    source = _source(db, "group")
    job = _job(db, source)
    rows = [_entry(db, source, job) for _ in range(2)]
    ids = [UUID(row.uid) for row in rows]
    service = ReaderService(db)
    intent = SelectionIntent(action="read", origin="source")
    for override in (
        {"expanded_ids": (ids[1],)},
        {"explicit_ids": (ids[1],)},
        {"tracking_mode": "independent"},
        {"origin": "folder", "folder_uid": uuid4()},
    ):
        with pytest.raises(ValueError):
            service.freeze_entries(ids[:1], intent.model_copy(update=override))
    selection = service.freeze_entries(ids, intent)
    command = ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action="read")
    with pytest.raises(ReaderConflict):
        service.apply(command.model_copy(update={"action": "read_and_review"}))
    with pytest.raises(ReaderConflict):
        service.apply(command.model_copy(update={"folder_uid": uuid4()}))
    other = WatchlistsDatabase(125, backend=db.backend)
    assert backfill_reader(other, limit=1) == 0
    with pytest.raises(KeyError):
        ReaderService(other).apply(command)
    with pytest.raises(KeyError):
        ReaderService(other).freeze_entries(ids, intent)
    db.update_item_flags(rows[1].id, is_read=False)
    with pytest.raises(ReaderConflict):
        service.apply(command)
    assert db.get_item(rows[0].id).read_version == 0
    assert not any(db.get_item(row.id).reviewed for row in rows)


@pytest.mark.parametrize(
    ("action", "is_read", "reviewed"),
    [
        ("read", True, False),
        ("unread", False, False),
        ("review", False, True),
        ("unreview", True, False),
        ("read_and_review", True, True),
    ],
)
def test_action_is_confined_to_explicit_copy(
    db: WatchlistsDatabase, action: str, is_read: bool, reviewed: bool
) -> None:
    """A second occurrence of the same URL is neither read nor certified implicitly."""
    source = _source(db, "copies")
    job = _job(db, source)
    row = _entry(db, source, job)
    other = _entry(db, source, job)
    if action in ("unread", "unreview"):
        db.update_item_flags(row.id, is_read=True, reviewed=action == "unreview")
    service = ReaderService(db)
    selection = service.freeze_entries([UUID(row.uid)], SelectionIntent(action=action, origin="run"))
    service.apply(ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action=action))
    item = db.get_item(row.id)
    assert (item.is_read, bool(item.reviewed)) == (is_read, reviewed)
    assert db.get_item(other.id) == other


def test_reader_filter_and_run_history(db: WatchlistsDatabase) -> None:
    """An edited status cannot convert a diagnostic into a successful ingestion."""
    source = _source(db, "eligibility")
    job = _job(db, source)
    good = _entry(db, source, job)
    ignored = _entry(db, source, job)
    db.update_item_flags(ignored.id, status="ignored")
    diagnostic = db.record_scraped_item(
        run_id=good.run_id,
        job_id=job.id,
        source_id=source.id,
        media_id=None,
        media_uuid=None,
        url=None,
        title="filtered",
        summary=None,
        published_at=None,
        tags=[],
        status="filtered",
    )
    assert db.list_items(status="filtered")[0] == [diagnostic]
    db.update_item_flags(diagnostic.id, status="ingested")
    assert db.list_items()[0] == [good]
    assert db.list_items(run_id=good.run_id)[1] == 2
    assert db.list_items(run_id=ignored.run_id)[1] == 1
    for scope in ({"run_id": good.run_id}, {"job_id": job.id}):
        page, _ = db.list_items(**scope, sort="unread_first", limit=1)
        assert page[0].id == good.id
    assert db.get_item_smart_counts()["all"] == db.get_item_smart_counts()["unread"] == 1
    assert db.get_item_smart_counts(run_id=good.run_id)["unread"] == 1
    result = db.batch_update_items(
        watchlist_id=job.watchlist_id, scope={"is_read": False}, is_read=True, versions=_inspected_versions(db, good.id)
    )
    assert result["changed_ids"] == [good.id]
    assert db.get_item_smart_counts()["unread"] == 0
    assert not db.get_item(ignored.id).is_read and not db.get_item(diagnostic.id).is_read
    result = db.batch_update_items(
        watchlist_id=job.watchlist_id,
        scope={"run_id": good.run_id},
        is_read=False,
        versions=_inspected_versions(db, good.id),
    )
    assert result["matched_ids"] == [good.id]
    result = db.batch_update_items(
        watchlist_id=job.watchlist_id,
        item_ids=[good.id, ignored.id, diagnostic.id],
        is_read=True,
        versions=_inspected_versions(db, good.id),
    )
    assert result["failed_ids"] == [ignored.id, diagnostic.id] and result["changed_ids"] == [good.id]
    db.update_item_flags(ignored.id, status="ingested")
    assert db.get_item_smart_counts()["unread"] == 1


@pytest.mark.parametrize("combined", [False, True])
def test_review_requires_inspected_copies(db: WatchlistsDatabase, combined: bool) -> None:
    """A new queued copy must keep its warning even when it matches the original query."""
    source = _source(db, "late")
    job = _job(db, source)
    first = _entry(db, source, job)
    db.update_item_flags(first.id, queued_for_briefing=True)
    action = "read_and_review" if combined else "review"
    service = ReaderService(db)
    inspected = service.freeze_entries([UUID(first.uid)], SelectionIntent(action=action, origin="source"))
    late = _entry(db, source, job)
    db.update_item_flags(late.id, queued_for_briefing=True)
    with pytest.raises(ReaderConflict):
        db.batch_update_items(
            watchlist_id=job.watchlist_id,
            scope={"queued_for_briefing": True},
            reviewed=True,
            is_read=True if combined else None,
        )
    assert not db.get_item(first.id).reviewed
    service.apply(ReadCommand(operation_id=uuid4(), selection_id=inspected.selection_id, action=action))
    assert db.get_item(first.id).reviewed
    assert [row.id for row in db.list_items(queued_for_briefing=True, reviewed=False)[0]] == [late.id]
    assert not db.get_item(late.id).is_read


def test_concurrent_operation_replays_once(db: WatchlistsDatabase) -> None:
    """Only one revision and one human review should be recorded across simultaneous retries."""
    source = _source(db, "retry")
    row = _entry(db, source, _job(db, source))
    service = ReaderService(db)
    selection = service.freeze_entries([UUID(row.uid)], SelectionIntent(action="read_and_review", origin="source"))
    command = ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action="read_and_review")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(service.apply, [command, command])
    assert first == second and first.changed == (UUID(row.uid),)
    item = db.get_item(row.id)
    assert item.review_writer == 1 and item.read_version == selection.frozen_seq + 1


def test_same_value_human_decision_invalidates_selection(db: WatchlistsDatabase) -> None:
    """A same-value explicit review remains newer than earlier selections."""
    source = _source(db, "stale")
    row = _entry(db, source, _job(db, source))
    service = ReaderService(db)
    selection = service.freeze_entries([UUID(row.uid)], SelectionIntent(action="review", origin="source"))
    db.update_item_flags(row.id, reviewed=False)
    with pytest.raises(ReaderConflict):
        service.apply(ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action="review"))
    item = db.get_item(row.id)
    assert not item.reviewed and item.read_version == 0


def test_restoring_a_feed_cannot_reactivate_an_older_selection(db: WatchlistsDatabase) -> None:
    """A restored UID is still fenced by the deletion sequence."""
    source = _source(db, "restore")
    row = _entry(db, source, _job(db, source))
    service = ReaderService(db)
    selection = service.freeze_entries([UUID(row.uid)], SelectionIntent(action="read", origin="source"))
    db.delete_source_reversible(source.id, undo_window_seconds=60)
    db.restore_source(source.id)
    with pytest.raises(ReaderConflict):
        service.apply(ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action="read"))
    assert not db.get_item(row.id).is_read


@settings(max_examples=10, deadline=None)
@given(st.lists(st.sampled_from(["read", "unread", "review", "unreview", "read_and_review"]), min_size=1, max_size=8))
def test_decisions_preserve_the_other_channel(tmp_path_factory: pytest.TempPathFactory, actions: list[str]) -> None:
    """Arbitrary manual decisions and retries must preserve every earlier Shared snapshot."""
    store = _make_db(tmp_path_factory.mktemp("reader"))
    assert backfill_reader(store, limit=1) == 0
    source = _source(store, "sequence")
    item = _entry(store, source, _job(store, source))
    uid = UUID(item.uid)
    service = ReaderService(store)
    is_read = reviewed = False
    history = {}
    try:
        for action in actions:
            selection = service.freeze_entries([uid], SelectionIntent(action=action, origin="saved_view"))
            history[selection.frozen_seq] = is_read
            command = ReadCommand(operation_id=uuid4(), selection_id=selection.selection_id, action=action)
            result = service.apply(command)
            assert service.apply(command) == result
            if action in {"read", "unread", "read_and_review"}:
                is_read = action != "unread"
            if action in {"review", "unreview", "read_and_review"}:
                reviewed = action != "unreview"
            row = store.get_item(item.id)
            assert (row.is_read, bool(row.reviewed)) == (is_read, reviewed)
        for seq, expected in history.items():
            assert service.shared_read_at(uid, seq) == expected
    finally:
        store.backend.get_pool().close_all()
