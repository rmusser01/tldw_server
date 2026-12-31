"""Shared candidate, snapshot, permission and publication checks for Smart Folders."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from tldw_Server_API.app.api.v1.schemas.smart_folders import Folder, FolderDraft, History, ScanPage, ScanRequest, Scope
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import ScrapedItemRow, SourceRow, WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import folder_rules, folder_scan
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft, _edit, _rule
from tldw_Server_API.tests.Watchlists.test_reader_delivery import _store
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source
from tldw_Server_API.tests.Watchlists.test_reader_sync import three_copies

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WatchlistsDatabase:
    """Use a temporary, migrated Watchlists store."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    store = WatchlistsDatabase(124, backend=_store(tmp_path / "folder-scan.db"))
    backfill_reader(store, limit=1)
    return store


def _add(
    db: WatchlistsDatabase, source: SourceRow, title: str = "Physics", *, status: str = "ingested"
) -> ScrapedItemRow:
    """Store a retained entry without a monitor or an outbound request."""
    return db.record_scraped_item(
        source_id=source.id,
        job_id=None,
        run_id=None,
        media_id=None,
        media_uuid=None,
        title=title,
        url=f"https://example.org/{title}",
        summary=None,
        tags=[],
        published_at=None,
        status=status,
    )


def _request(folder: Folder, mode: str, *entries: ScrapedItemRow) -> ScanRequest:
    """Address the effective rule and current eligibility periods."""
    return ScanRequest(
        mode=mode,
        folder_uid=folder.uid,
        revision=folder.rule_revision,
        scope_version=folder.scope_version,
        entry_uids=tuple(UUID(e.uid) for e in entries),
    )


def test_preview_matches_incremental_and_rebuild(db: WatchlistsDatabase) -> None:
    """Different batches and orders of the same inputs must agree without changing originals."""
    feed = _source(db, "one")
    entries = [_add(db, feed, title) for title in ("Physics", "Biology", "physics 2", "physics 3")]
    _add(db, feed, status="filtered")
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    scanner = FolderScanner(db)
    request = _request(folder, "preview")
    first = scanner.scan(request, None, 2)
    assert not first.complete and first.processed == 2 and first.total == 4
    second = FolderScanner(db).scan(request, first.next_cursor, 2)
    preview_ids = {result.entry_uid for result in first.results + second.results if result.truth}
    complete_count = second.matched
    assert second.complete and second.next_cursor is None
    assert second.added == 3 and second.unchanged == second.removed == 0
    assert second.warning and second.unread_sources == 3
    assert not scanner.publish(request.scan_uid)
    preview_side_effects = list(scanner.members(folder.uid))
    assert preview_side_effects == []
    assert FolderService(db).get(folder.uid).active_revision is None

    for entry in reversed(entries):
        live = _request(folder, "incremental", entry)
        scanner.scan(live, None, 1)
        assert scanner.publish(live.scan_uid)
    live_ids = {member.entry_uid for member in scanner.members(folder.uid)}
    rebuild = _request(folder, "rebuild")
    page = scanner.scan(rebuild, None, 1)
    while page.next_cursor:
        page = scanner.scan(rebuild, page.next_cursor, 3)
    assert page.unchanged == 3 and page.removed == page.added == 0
    assert scanner.publish(rebuild.scan_uid)
    rebuilt_ids = {member.entry_uid for member in scanner.members(folder.uid)}
    assert preview_ids == live_ids == rebuilt_ids
    assert complete_count == len(preview_ids)
    assert all(not db.get_item(entry.id).is_read for entry in entries)
    assert all(not db.get_item(entry.id).reviewed for entry in entries)


def test_preview_does_not_remove_unobserved_matches(db: WatchlistsDatabase) -> None:
    """Neither omitted sample rows nor newer live arrivals count as removed by an unchanged rule."""
    source = _source(db, "observed")
    for _ in range(4):
        _add(db, source)
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    scanner = FolderScanner(db)
    build = _request(folder, "rebuild")
    scanner.scan(build, None, 10)
    assert scanner.publish(build.scan_uid)
    sample = scanner.scan(ScanRequest(mode="sample", draft=_edit(folder)), None, 2)
    assert (sample.removed, sample.unchanged) == (0, 2)
    preview = scanner.scan(ScanRequest(mode="preview", draft=_edit(folder)), None, 10)
    incremental = _request(folder, "incremental", _add(db, source))
    scanner.scan(incremental, None, 10)
    assert scanner.publish(incremental.scan_uid)
    assert scanner.progress(preview.scan_uid).removed == 0


def test_catchup_revalidates_inputs_and_keeps_previous_revision(db: WatchlistsDatabase) -> None:
    """A rebuild catches arrivals and ignores in bounded work before switching revisions."""
    service = FolderService(db)
    source = _source(db, "alpha")
    old = _add(db, source)
    original = service.save(_draft(Scope(mode="all")), None)
    scanner = FolderScanner(db)
    initial = scanner.scan(_request(original, "rebuild"), None, 1)
    assert scanner.publish(initial.scan_uid)
    newer = service.save(_edit(original, rule=_rule("tidal"), file_on_match=True), original.revision)
    staged = scanner.scan(_request(newer, "rebuild"), None, 1)
    assert staged.removed == 1
    assert [m.entry_uid for m in scanner.members(original.uid)] == [UUID(old.uid)]
    assert scanner.members(original.uid)[0].stale
    arrivals = [_add(db, source, "tidal") for _ in range(3)]
    assert not scanner.publish(staged.scan_uid)
    assert scanner.progress(staged.scan_uid).state == "catching_up"
    assert service.get(original.uid).active_revision == original.rule_revision
    db.update_item_flags(arrivals[2].id, status="ignored")
    assert not scanner.publish(staged.scan_uid)
    db.update_item_flags(arrivals[1].id, is_read=False)
    assert not scanner.publish(staged.scan_uid)
    assert scanner.publish(staged.scan_uid)
    assert scanner.progress(staged.scan_uid).matched == 2
    assert scanner.progress(staged.scan_uid).removed == 1
    subsequent = scanner.scan(_request(newer, "rebuild"), None, 10)
    assert scanner.publish(subsequent.scan_uid)
    assert scanner.progress(staged.scan_uid).matched == 2
    assert service.get(original.uid).active_revision == newer.rule_revision
    members = scanner.members(original.uid)
    assert [m.entry_uid for m in members] == [UUID(e.uid) for e in reversed(arrivals[:2])]
    assert members[0].read_version == db.get_item(arrivals[1].id).read_version
    assert not members[1].is_history
    assert not db.get_item(arrivals[0].id).is_read


def test_foreign_draft_and_sample_targets(db: WatchlistsDatabase) -> None:
    """Opaque IDs for another reader cannot be used to address a draft or an individual sample."""
    other = WatchlistsDatabase(125, backend=db.backend)
    backfill_reader(other, limit=1)
    foreign = _source(other, "foreign")
    article = _add(other, foreign)
    scanner = FolderScanner(db)
    with pytest.raises(KeyError):
        scanner.scan(ScanRequest(draft=_draft(Scope(source_uids=[foreign.uid])), mode="preview"), None, 2)
    with pytest.raises(KeyError):
        scanner.scan(
            ScanRequest(draft=_draft(Scope(mode="all")), mode="sample", entry_uids=(UUID(article.uid),)), None, 1
        )


def test_targeted_restore_and_late_metadata(db: WatchlistsDatabase) -> None:
    """Restoration and enrichment can admit a match but never recreate delivery eligibility."""
    service = FolderService(db)
    source = _source(db, "early")
    folder = service.save(FolderDraft(name="Topic", rule=_rule(), scope=Scope(mode="all"), file_on_match=True), None)
    initial = _add(db, source)
    missing = _add(db, source, "")
    scanner = FolderScanner(db)
    scan = scanner.scan(_request(folder, "rebuild"), None, 10)
    assert scanner.publish(scan.scan_uid)
    assert not scanner.members(folder.uid)[0].is_history
    db.update_item_flags(initial.id, status="ignored")
    assert scanner.members(folder.uid) == []
    db.update_item_flags(initial.id, status="ingested")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(missing.uid, {"title": "Physics"})
    targeted = scanner.scan(_request(folder, "incremental", initial, missing), None, 10)
    assert scanner.publish(targeted.scan_uid)
    partial = scanner.members(folder.uid)
    assert len(partial) == 2 and all(m.is_history for m in partial)
    rebuild = scanner.scan(_request(folder, "rebuild"), None, 10)
    assert scanner.publish(rebuild.scan_uid)
    assert scanner.members(folder.uid) == partial


def test_superseded_revision_and_rejoining_source(db: WatchlistsDatabase) -> None:
    """A rename preserves work, a gap in a source or an effective rule edit fences it."""
    service = FolderService(db)
    source = _source(db, "dynamic")
    group = db.create_group("Group", None, None)
    db.set_source_groups(source.id, [group.id])
    folder = service.save(_draft(Scope(group_uids=[group.uid])), None)
    _add(db, source)
    scanner = FolderScanner(db)
    current = scanner.scan(_request(folder, "incremental"), None, 5)
    renamed = service.save(_edit(folder, name="Renamed"), folder.revision)
    assert scanner.publish(current.scan_uid)
    assert not scanner.members(folder.uid)[0].is_history
    stale = scanner.scan(_request(renamed, "rebuild"), None, 5)
    db.set_source_groups(source.id, [])
    assert scanner.members(folder.uid) == []
    db.set_source_groups(source.id, [group.id])
    assert not scanner.publish(stale.scan_uid)
    assert scanner.members(folder.uid) == []
    fresh = service.get(folder.uid)
    next_page = scanner.scan(_request(fresh, "rebuild"), None, 5)
    assert next_page.results[0].is_history
    service.save(_edit(fresh, rule=_rule("other")), fresh.revision)
    assert not scanner.publish(next_page.scan_uid)
    with pytest.raises(FolderConflict):
        scanner.scan(_request(fresh, "rebuild"), None, 5)


def test_immediate_sample_is_labelled_and_bounded(db: WatchlistsDatabase) -> None:
    """A sample reports workload and misses, with no continuation or authorization."""
    source = _source(db, "sample")
    for _ in range(52):
        _add(db, source)
    miss = _add(db, source, "Biology")
    draft = _draft(Scope(mode="all"))
    scanner = FolderScanner(db)
    sample = scanner.scan(ScanRequest(draft=draft, mode="sample"), None, 1000)
    assert sample.total == 53 and sample.processed == 50
    assert sample.next_cursor is None and sample.estimated and not sample.complete
    assert sample.warning and sample.matched == 49
    assert sample.results[0].entry_uid == UUID(miss.uid) and sample.results[0].reasons[0].truth is False
    specific = scanner.scan(ScanRequest(draft=draft, mode="sample", entry_uids=(UUID(miss.uid),)), None, 1)
    assert not specific.warning and specific.matched == 0 and specific.total == 1
    assert not scanner.publish(sample.scan_uid)
    exact = scanner.scan(ScanRequest(draft=draft, mode="preview"), None, 1000)
    assert exact.total == 53 and exact.complete and not exact.estimated


def test_preview_freezes_owner_versions_and_protected_counts(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three unread source copies share one verified protected article across pages."""
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    _, _, ids, article = three_copies(db, collections, monkeypatch)
    sync = ReadingSync(db, collections)
    intent = SelectionIntent(action="unread", origin="source")
    sync.apply_linked(sync.freeze(intent, ids[:1]), False, uuid4())
    before = collections.get_content_item(article.id).read_version
    scanner = FolderScanner(db, collections)
    request = ScanRequest(draft=FolderDraft(name="All", scope=Scope(mode="all"), rule=_rule("Article")), mode="preview")
    first = scanner.scan(request, None, 2)
    page = scanner.scan(request, first.next_cursor, 2)
    assert page.complete and page.unread_sources == 3 and page.unread_articles == 1
    assert page.protected_sources == page.protected_articles == 1
    assert not page.unresolved_articles
    assert collections.get_content_item(article.id).read_version == before
    sync.set_preference("watchlists_only", 0)
    with pytest.raises(FolderConflict):
        scanner.progress(page.scan_uid)
    projected = scanner.scan(request.model_copy(update={"scan_uid": uuid4()}), None, 5)
    assert projected.unread_articles == projected.protected_articles == 0


def test_cursor_owner_binding_cutoff_and_expiry(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """A consumed, expired or foreign cursor cannot revisit an obsolete target snapshot."""
    source = _source(db, "history")
    old = _add(db, source)
    service = FolderService(db)
    folder = service.save(
        FolderDraft(name="New", scope=Scope(mode="all"), rule=_rule(), history=History(mode="future")), None
    )
    _add(db, source)
    _add(db, source)
    foreign = WatchlistsDatabase(125, backend=db.backend)
    backfill_reader(foreign, limit=1)
    scanner = FolderScanner(db)
    request = _request(folder, "preview")
    page = scanner.scan(request, None, 1)
    token = page.next_cursor
    assert token and scanner.progress(request.scan_uid).next_cursor == token
    with pytest.raises(KeyError):
        FolderScanner(foreign).scan(request, token, 1)
    with pytest.raises(KeyError):
        FolderScanner(foreign).scan(request, None, 1)
    with pytest.raises(FolderConflict):
        scanner.scan(request.model_copy(update={"mode": "rebuild"}), token, 1)
    _add(db, source)
    last = scanner.scan(request, token, 10)
    assert last.matched == 2 and last.total == 2
    assert UUID(old.uid) not in {r.entry_uid for r in last.results}
    with pytest.raises(FolderConflict):
        scanner.scan(request, token, 1)
    monkeypatch.setattr(folder_scan, "SCAN_LIFETIME", timedelta(seconds=-1))
    expired = scanner.scan(_request(folder, "rebuild"), None, 1)
    with pytest.raises(FolderConflict):
        scanner.progress(expired.scan_uid)
    assert not scanner.publish(expired.scan_uid)


def test_draft_scope_cannot_change_between_pages(db: WatchlistsDatabase) -> None:
    """Removing a path must not expose another draft page of newly inaccessible entries."""
    source = _source(db, "draft")
    group = db.create_group("Draft", None, None)
    db.set_source_groups(source.id, [group.id])
    _add(db, source)
    _add(db, source)
    scanner = FolderScanner(db)
    request = ScanRequest(draft=_draft(Scope(group_uids=[group.uid])), mode="preview")
    page = scanner.scan(request, None, 1)
    db.set_source_groups(source.id, [])
    with pytest.raises(FolderConflict):
        scanner.scan(request, page.next_cursor, 1)


def test_unknown_timeout_never_completes_a_preview(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exhausted evaluator budget is a retriable partial result."""
    source = _source(db, "timeout")
    _add(db, source)
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    monkeypatch.setattr(folder_rules, "ENTRY_BUDGET_SECONDS", 0)
    scanner = FolderScanner(db)
    for mode in ("preview", "rebuild"):
        page = scanner.scan(_request(folder, mode), None, 10)
        assert not page.complete and page.pending == 1 and page.state == "pending"
        assert page.results[0].reasons[0].issue == "timeout"
        assert not scanner.publish(page.scan_uid)


def test_lease_loss_rolls_back_progress_and_publication(db: WatchlistsDatabase) -> None:
    """The final lease check is in the same transaction as cursor and membership updates."""
    source = _source(db, "lease")
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    _add(db, source)
    _add(db, source)
    request = _request(folder, "rebuild")
    scanner = FolderScanner(db)
    first = scanner.scan(request, None, 1)
    connection = []

    def lose_lease(conn: Any, page: ScanPage) -> None:
        """Expire after writing the next cursor but before transaction commit."""
        connection.append(conn)

    def check(conn: Any) -> None:
        """Simulate an independent lease token changing during evaluation."""
        if connection and connection[-1] is conn:
            raise RuntimeError("lost lease")

    interrupted = FolderScanner(db, fence=check, on_progress=lose_lease)
    with pytest.raises(RuntimeError, match="lost lease"):
        interrupted.scan(request, first.next_cursor, 1)
    assert scanner.progress(request.scan_uid).next_cursor == first.next_cursor
    scanner.scan(request, first.next_cursor, 1)
    connection.clear()
    with pytest.raises(RuntimeError, match="lost lease"):
        interrupted.publish(request.scan_uid)
    assert scanner.members(folder.uid) == []
    assert scanner.publish(request.scan_uid)


@pytest.mark.parametrize("change", ["swap", "read", "enrich"])
def test_pre_cutoff_changes_require_new_preview(db: WatchlistsDatabase, change: str) -> None:
    """Two pages may not count incompatible active sets or mix input or read versions."""
    feed = _source(db, "swap")
    _add(db, feed, "Oldest")
    restored = _add(db, feed)
    db.update_item_flags(restored.id, status="ignored")
    first = _add(db, feed)
    scanner = FolderScanner(db)
    request = ScanRequest(draft=_draft(Scope(mode="all")), mode="preview")
    page = scanner.scan(request, None, 1)
    assert page.results[0].entry_uid == UUID(first.uid)
    if change == "swap":
        db.update_item_flags(first.id, status="ignored")
        db.update_item_flags(restored.id, status="ingested")
    elif change == "read":
        db.update_item_flags(first.id, is_read=True)
    else:
        with db.transaction() as conn:
            DeliveryRepository(db, conn).enrich(first.uid, {"summary": "New metadata"})
    with pytest.raises(FolderConflict, match="stale"):
        scanner.scan(request, page.next_cursor, 10)
    with pytest.raises(FolderConflict, match="stale"):
        scanner.progress(page.scan_uid)


@pytest.mark.parametrize("action", ["progress", "continue"])
def test_expiring_staged_entry_and_restoring_older_entry_invalidates_preview(
    db: WatchlistsDatabase, action: str
) -> None:
    """A retention cascade cannot erase the fact that the caller saw a different first page."""
    feed = _source(db, "expiring")
    other = _source(db, "restored")
    oldest = _add(db, other)
    replacement = _add(db, other)
    db.update_item_flags(replacement.id, status="ignored")
    first = _add(db, feed)
    scanner = FolderScanner(db)
    request = ScanRequest(draft=_draft(Scope(mode="all")), mode="preview")
    page = scanner.scan(request, None, 1)
    assert page.total == 2 and page.results[0].entry_uid == UUID(first.uid)
    assert scanner.progress(page.scan_uid).processed == 1

    # The newer delivery is outside the preview cutoff. Retention expires only
    # the already-staged copy and its result, then the older copy returns.
    _add(db, feed)
    with db.transaction() as conn:
        DeliveryRepository(db, conn).expire(feed.uid, maximum=1, days=0)
    with pytest.raises(KeyError):
        db.get_item(first.id)
    db.update_item_flags(replacement.id, status="ingested")
    with pytest.raises(FolderConflict, match="stale"):
        if action == "progress":
            scanner.progress(page.scan_uid)
        else:
            scanner.scan(request, page.next_cursor, 10)
    fresh = scanner.scan(ScanRequest(draft=request.draft, mode="preview", cutoff_seq=page.cutoff_seq), None, 10)
    assert fresh.complete and fresh.total == page.total
    assert {result.entry_uid for result in fresh.results} == {UUID(oldest.uid), UUID(replacement.uid)}


def test_overlapping_publications_compare_to_live_membership(db: WatchlistsDatabase) -> None:
    """The second publisher observes what the first already activated."""
    feed = _source(db, "overlap")
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    _add(db, feed)
    scanner = FolderScanner(db)
    first = scanner.scan(_request(folder, "rebuild"), None, 10)
    second = scanner.scan(_request(folder, "rebuild"), None, 10)
    assert scanner.publish(first.scan_uid)
    assert scanner.publish(second.scan_uid)
    assert scanner.progress(first.scan_uid).added == 1
    final = scanner.progress(second.scan_uid)
    assert final.added == final.removed == 0 and final.unchanged == 1


def test_foreign_incremental_cannot_activate_and_ignored_cleanup_is_owned(db: WatchlistsDatabase) -> None:
    """An ignored target is still owned. Another user's entry cannot authorize an empty activation."""
    foreign = WatchlistsDatabase(125, backend=db.backend)
    backfill_reader(foreign, limit=1)
    other = _add(foreign, _source(foreign, "foreign"))
    own = _add(db, _source(db, "mine"))
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    scanner = FolderScanner(db)
    request = _request(folder, "incremental", other)
    with pytest.raises(KeyError):
        scanner.scan(request, None, 10)
    assert not scanner.publish(request.scan_uid)
    assert FolderService(db).get(folder.uid).active_revision is None
    db.update_item_flags(own.id, status="ignored")
    empty = scanner.scan(_request(folder, "incremental", own), None, 10)
    assert scanner.publish(empty.scan_uid)
    assert FolderService(db).get(folder.uid).active_revision is None
    db.update_item_flags(own.id, status="ingested")
    current = scanner.scan(_request(folder, "incremental", own), None, 10)
    assert scanner.publish(current.scan_uid)
    db.update_item_flags(own.id, status="ignored")
    cleanup = scanner.scan(_request(folder, "incremental", own), None, 10)
    assert scanner.publish(cleanup.scan_uid)
    assert scanner.members(folder.uid) == []
