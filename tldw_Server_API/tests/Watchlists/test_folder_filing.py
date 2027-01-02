"""Reversible filing, protected counterparts and independent reading queues."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.smart_folders import Folder, FolderDraft, ScanPage, Scope
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import delivery
from tldw_Server_API.app.core.Watchlists.filing import FilingService
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.tests.Watchlists.test_folder_scan import _request
from tldw_Server_API.tests.Watchlists.test_folder_scope import _rule
from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed, _store

pytestmark = pytest.mark.unit


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Use fresh, migrated stores and a verified standalone subscription."""
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("WATCHLISTS_SMART_FOLDER_USERS", "124")
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    db = WatchlistsDatabase(124, backend=_store(tmp_path / "reader.db"))
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    source = _feed(db, "first")
    service = delivery.DeliveryService(db, collections)
    assert service.migrate()
    return db, collections, service, UUID(source.uid)


def _folder(db: WatchlistsDatabase, *, automatic: bool = True, independent: bool = False) -> Folder:
    """Save a folder matching the test delivery."""
    return FolderService(db).save(
        FolderDraft(
            name="Topic",
            rule=_rule("Article"),
            scope=Scope(mode="all"),
            independent=independent,
            file_on_match=automatic,
        ),
        None,
    )


def _scan(scanner: FolderScanner, folder: Folder, mode: str = "rebuild") -> ScanPage:
    """Finish real paged evaluation and publication without automatic worker effects."""
    request = _request(folder, mode)
    page = scanner.scan(request, None, 200)
    while page.next_cursor:
        page = scanner.scan(request, page.next_cursor, 200)
    if mode != "preview":
        assert scanner.publish(page.scan_uid)
    return page


def test_overlapping_filings_protect_newer_manual_unread(stores: tuple) -> None:
    """Each independent justification survives the other folder's undo."""
    db, collections, service, feed = stores
    first, second = _folder(db), _folder(db)
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    for folder in (first, second):
        _scan(scanner, folder)
    filing = FilingService(db, collections)
    sync = ReadingSync(db, collections)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [entry])
    a, b = [filing.file(selection, folder_uid=f.uid, preview_uid=None) for f in (first, second)]
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read
    assert not db.get_item(1).reviewed
    assert FolderService(db).summary(first.uid).unread == 1
    filing.undo(a.uid)
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read
    filing.undo(b.uid)
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    assert not filing.undo(b.uid).changed
    assert not filing.file(selection, folder_uid=first.uid, preview_uid=None).eligible

    later = service.register(feed, {**ARTICLE, "guid": "later", "url": "https://example.org/later"}, monitor_uid=None)
    _scan(scanner, first)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [later])
    batch = filing.file(selection, folder_uid=first.uid, preview_uid=None)
    assert db.get_item(2).is_read
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="read"), [later]), True, uuid4())
    assert not filing.undo(batch.uid).changed
    assert db.get_item(2).is_read

    article = UUID(collections.get_content_item(1).uid)
    sync.apply_linked(sync.freeze(SelectionIntent(origin="collections", action="unread"), [article]), False, uuid4())
    copy = service.register(UUID(_feed(db, "second").uid), ARTICLE, monitor_uid=None)
    other = FolderService(db).get(first.uid)
    _scan(scanner, other)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [copy])
    filing.file(selection, folder_uid=other.uid, preview_uid=None)
    assert db.get_item(3).is_read and not collections.get_content_item(1).is_read


def _act(sync: ReadingSync, folder: Folder, entry: UUID, action: str) -> None:
    """Use the same server-side resolution and verified operation as the API."""
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest, ReadCommand

    frozen = sync.freeze_folder(
        FolderSelectionRequest(
            origin="folder",
            folder_uid=folder.uid,
            revision=folder.revision,
            action=action,
            selection="entry",
            ids=(entry,),
        )
    )
    sync.apply(
        ReadCommand(selection_id=frozen.selection_id, folder_uid=folder.uid, operation_id=uuid4(), action=action)
    )


@pytest.mark.parametrize("before", [True, False])
def test_delayed_local_inheritance(stores: tuple, before: bool) -> None:
    """Private inheritance uses eligibility even when a human action precedes delayed results."""
    from tldw_Server_API.app.core.Watchlists.reader_state import ReaderService

    db, collections, service, feed = stores
    first, second = _folder(db, independent=True), _folder(db)
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    sync = ReadingSync(db, collections)
    if not before:
        _scan(scanner, first)
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="read"), [entry]), True, uuid4())
    if before:
        _scan(scanner, first)
    _scan(scanner, second)
    assert not ReaderService(db).local_read(first.uid, entry, db.get_item(1).arrival_seq)
    assert [FolderService(db).summary(f.uid).unread for f in (first, second)] == [1, 0]
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), [entry]), False, uuid4())
    _act(sync, first, entry, "read")
    assert [FolderService(db).summary(f.uid).unread for f in (first, second)] == [0, 1]
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read
    _act(sync, first, entry, "unread")
    assert [FolderService(db).summary(f.uid).unread for f in (first, second)] == [1, 1]
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read
    assert _scan(scanner, second, "preview").unread_groups == 1


@pytest.mark.parametrize("change", ["none", "manual", "preference", "undo", "deleted", "rollout"])
def test_pending_filing_never_replays_a_newer_choice(
    stores: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A failed counterpart write is durable, one-hop, fenced and reversible."""
    db, _, _, feed = stores
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "articles.db"))
    service = delivery.DeliveryService(db, collections)
    folder = _folder(db)
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [entry])

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("offline")

    article = UUID(collections.get_content_item(1).uid)
    with monkeypatch.context() as patch:
        patch.setattr(collections, "apply_article_read", unavailable)
        batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
        assert batch.pending == (article,) and db.get_item(1).is_read
    if change == "manual":
        sync.apply_linked(
            sync.freeze(SelectionIntent(origin="collections", action="unread"), [article]), False, uuid4()
        )
    elif change == "preference":
        sync.set_preference("watchlists_only", 0)
        sync.set_preference("unified", 1)
    elif change == "undo":
        filing.undo(batch.uid)
    elif change == "deleted":
        collections.delete_content_item(1)
    elif change == "rollout":
        monkeypatch.delenv("WATCHLISTS_SMART_FOLDER_USERS")
    sync.retry_pending(10)
    monkeypatch.setenv("WATCHLISTS_SMART_FOLDER_USERS", db.user_id)
    assert not sync.retry_pending(10)
    if change != "deleted":
        assert collections.get_content_item(1).is_read == (change == "none")
    if change == "none":
        assert article in filing.undo(batch.uid).changed
        assert not collections.get_content_item(1).is_read


def test_edit_retires_prior_filing_authority(stores: tuple) -> None:
    """A cancelled and failed replacement never borrows the previous revision's authority."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs, ScanCancelled
    from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    db, collections, _, _ = stores
    source = db.get_source(1)
    jobs = FolderJobs(db)
    history = _add(db, source, "new")
    initial = _folder(db)
    old = jobs.claim(_take(jobs.manager, "old"))
    delayed = _add(db, source, "Article delayed")
    assert old.batch(collections).state == "ready"
    fresh = FolderService(db).save(_edit(initial, rule=_rule("new")), initial.revision)
    assert not old.publish(collections)
    previous = _add(db, source, "Article only")
    new = _add(db, source, "new only")
    missing = _add(db, source, "")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(missing.uid, {"title": "new"})
    current = jobs.claim(_take(jobs.manager, "replace"))
    assert current.batch(collections).state == "ready"
    jobs.cancel(current.request.scan_uid)
    with pytest.raises(ScanCancelled):
        current.publish(collections)
    jobs.retry(current.request.scan_uid)
    failed = jobs.claim(_take(jobs.manager, "failed"))
    failed.fail("scan_failed")
    assert not any(db.get_item(x.id).is_read for x in (history, previous, new, delayed, missing))
    jobs.retry(failed.request.scan_uid)
    retry = jobs.claim(_take(jobs.manager, "retry"))
    assert retry.batch(collections).state == "ready"
    assert retry.batch(collections).state == "published"
    assert FolderService(db).get(fresh.uid).active_revision == fresh.rule_revision
    assert [db.get_item(x.id).is_read for x in (history, previous, new, delayed, missing)] == [
        False,
        False,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize(
    "action",
    [
        "preview",
        "rebuild",
        "file",
        "source",
        "folder_read",
        "folder_unread",
        "collections_read",
        "collections_unread",
        "review",
    ],
)
def test_action_table(stores: tuple, automatic: bool, independent: bool, unified: bool, action: str) -> None:
    """Check all target channels independently, including explicit same-value decisions."""
    db, collections, service, feed = stores
    sync = ReadingSync(db, collections)
    if not unified:
        sync.set_preference("watchlists_only", 0)
    folder = _folder(db, automatic=automatic, independent=independent)
    uid = service.register(feed, ARTICLE, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    source = shared = local = article = review = False
    if action == "preview":
        _scan(scanner, folder, "preview")
        FolderService(db).page(folder.uid, None, True, 10)
    elif action == "rebuild":
        _scan(scanner, folder)
    elif action == "file":
        if automatic:
            selection = sync.freeze(SelectionIntent(origin="source", action="read"), [uid])
            FilingService(db, collections).file(selection, folder_uid=folder.uid, preview_uid=None)
            source = True
            article = unified
    elif action == "source":
        sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="read"), [uid]), True, uuid4())
        source = shared = True
        article = unified
    elif action.startswith("folder"):
        _act(sync, folder, uid, "read")
        if action == "folder_unread":
            _act(sync, folder, uid, "unread")
        source = independent or action == "folder_read"
        local = independent and action == "folder_read"
        shared = not independent and action == "folder_read"
        article = source and unified
    elif action.startswith("collections"):
        aid = UUID(collections.get_content_item(1).uid)
        sync.apply_linked(sync.freeze(SelectionIntent(origin="collections", action="read"), [aid]), True, uuid4())
        if action == "collections_unread":
            sync.apply_linked(
                sync.freeze(SelectionIntent(origin="collections", action="unread"), [aid]), False, uuid4()
            )
        article = action == "collections_read"
        shared = source = unified and article
    else:
        _act(sync, folder, uid, "review")
        review = True
    row = FolderService(db).page(folder.uid, None, False, 10).groups[0].representative
    assert (
        db.get_item(1).is_read,
        row.shared_read,
        row.local_read,
        collections.get_content_item(1).is_read,
        row.reviewed,
    ) == (source, shared, local if independent else None, article, review)
    assert row.is_read == (local if independent else shared)


def test_1240_historical_entries(stores: tuple) -> None:
    """Saving leaves all 320 unread originals and their folder queues untouched."""
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import ReadCommand
    from tldw_Server_API.app.core.Watchlists.reader_state import ReaderService
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add

    db, collections, _, _ = stores
    feed = db.get_source(1)
    entries = [UUID(_add(db, feed, f"Article{n}").uid) for n in range(1240)]
    reader = ReaderService(db)
    snapshot = reader.freeze_entries(entries[:920], SelectionIntent(origin="source", action="read"))
    reader.apply(ReadCommand(action="read", selection_id=snapshot.selection_id, operation_id=uuid4()))
    folder = _folder(db)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    preview = _scan(scanner, folder, "preview")
    assert preview.complete and preview.matched == 1240 and preview.unread_sources == 320
    assert db.list_items(is_read=False)[1] == 320
    filing = FilingService(db, collections)
    batch = filing.confirm(folder.uid, preview.snapshot_uid)
    assert batch.source_count == 320 and batch.article_count == 0
    assert len(batch.entry_uids) == batch.next_offset == 100
    assert filing.detail(folder.uid, batch.uid).next_offset == 100
    assert batch.target_count == 320 and batch.skipped_count == batch.pending_count == 0
    assert db.list_items(is_read=False)[1] == 0
    assert FolderService(db).summary(folder.uid).unread == 320
    assert len(filing.undo(batch.uid).changed) == 320
    assert db.list_items(is_read=False)[1] == 320
    with pytest.raises(FolderConflict):
        filing.confirm(folder.uid, preview.snapshot_uid)


@pytest.mark.parametrize(
    "case",
    [
        "expired",
        "partial",
        "new",
        "protected",
        "approved",
        "manual",
        "replaced",
        "preference",
        "edit",
        "unbound",
        "wrong_folder",
    ],
)
def test_historical_confirmation(stores: tuple, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a still-current complete, bound preview can authorize the original IDs."""
    from datetime import timedelta

    from tldw_Server_API.app.api.v1.schemas.smart_folders import ScanRequest
    from tldw_Server_API.app.core.Watchlists import folder_scan
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    db, collections, service, feed = stores
    uid = service.register(feed, ARTICLE, monitor_uid=None)
    folder = _folder(db)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    filing = FilingService(db, collections)
    sync = ReadingSync(db, collections)
    if case == "expired":
        monkeypatch.setattr(folder_scan, "SCAN_LIFETIME", timedelta(seconds=-1))
    if case in ("protected", "approved"):
        sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), [uid]), False, uuid4())
    if case == "unbound":
        page = scanner.scan(ScanRequest(mode="preview", draft=_edit(folder, uid=None)), None, 20)
    elif case == "partial":
        page = scanner.scan(_request(folder, "sample"), None, 20)
    else:
        page = _scan(scanner, folder, "preview")
    if case == "new":
        service.register(feed, {**ARTICLE, "guid": "new", "url": "https://example.org/new"}, monitor_uid=None)
    elif case == "manual":
        sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), [uid]), False, uuid4())
    elif case == "replaced":
        collections.delete_content_item(1)
    elif case == "preference":
        sync.set_preference("watchlists_only", 0)
        sync.set_preference("unified", 1)
    elif case == "edit":
        FolderService(db).save(_edit(folder, name="changed"), folder.revision)
    elif case == "wrong_folder":
        folder = _folder(db)
        _scan(scanner, folder)
    if case in {"manual", "protected", "approved"}:
        batch = filing.confirm(folder.uid, page.snapshot_uid, include_protected=case != "protected")
        if case == "approved":
            assert db.get_item(1).is_read and collections.get_content_item(1).is_read
            assert not FolderService(db).page(folder.uid, None, False, 10).groups[0].representative.shared_read
            assert len(filing.undo(batch.uid).changed) == 2
        else:
            assert batch.skipped[uid] == ("protected" if case == "protected" else "newer_decision")
    else:
        with pytest.raises((FolderConflict, KeyError)):
            filing.confirm(folder.uid, page.snapshot_uid)
    assert not db.get_item(1).is_read and not db.get_item(1).reviewed


@given(st.permutations([0, 1]), st.lists(st.sampled_from(["read", "unread", "retry"]), max_size=3))
@settings(max_examples=8, deadline=None)
def test_both_undo_orders(tmp_path_factory: pytest.TempPathFactory, order: list[int], actions: list[str]) -> None:
    """Retries never create new authority. A manual choice always outranks either batch."""
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp("filing")
        patch.setenv("JOBS_DB_PATH", str(root / "jobs.db"))
        patch.setenv("WATCHLISTS_SMART_FOLDER_USERS", "124")
        patch.delenv("JOBS_DB_URL", raising=False)
        patch.setattr(delivery, "_direct_default", lambda owner: False)
        db = WatchlistsDatabase(124, backend=_store(root / "watch.db"))
        collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
        source = _feed(db, "hypothesis")
        service = delivery.DeliveryService(db, collections)
        assert service.migrate()
        folders = (_folder(db), _folder(db))
        uid = service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
        filing = FilingService(db, collections)
        sync = ReadingSync(db, collections)
        scanner = FolderScanner(db, collections)
        selection = sync.freeze(SelectionIntent(origin="source", action="read"), [uid])
        batches = []
        for folder in folders:
            _scan(scanner, folder)
            batches.append(filing.file(selection, folder_uid=folder.uid, preview_uid=None))
        filing.undo(batches[order[0]].uid)
        assert db.get_item(1).is_read and collections.get_content_item(1).is_read
        expected = False
        for action in actions:
            if action == "retry":
                filing.file(selection, folder_uid=folders[order[0]].uid, preview_uid=None)
            else:
                expected = action == "read"
                sync.apply_linked(
                    sync.freeze(SelectionIntent(origin="source", action=action), [uid]), expected, uuid4()
                )
        filing.undo(batches[order[1]].uid)
        assert db.get_item(1).is_read == collections.get_content_item(1).is_read == expected
        db.backend.get_pool().close_all()


def test_tracking_switch_new_epoch_and_stale_group(stores: tuple) -> None:
    """A fresh switch and re-entry have distinct Local inheritance and version rules."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import ScanRequest
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest, ReadCommand
    from tldw_Server_API.app.core.Watchlists.reading_sync import ReaderConflict
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    db, collections, service, feed = stores
    folders = FolderService(db)
    sync = ReadingSync(db, collections)
    uid = service.register(feed, ARTICLE, monitor_uid=None)
    folder = _folder(db, independent=True)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    _act(sync, folder, uid, "read")
    prior = folders.page(folder.uid, None, False, 10).groups[0]
    frozen = sync.freeze_folder(
        FolderSelectionRequest(
            action="read",
            origin="folder",
            folder_uid=folder.uid,
            revision=folder.revision,
            selection="group",
            group_uid=prior.uid,
            group_version=prior.version,
        )
    )
    _act(sync, folder, uid, "unread")
    with pytest.raises(ReaderConflict):
        sync.apply(
            ReadCommand(action="read", folder_uid=folder.uid, selection_id=frozen.selection_id, operation_id=uuid4())
        )
    with pytest.raises(FolderConflict):
        folders.copies(folder.uid, prior.uid, prior.version, None, 10)
    _act(sync, folder, uid, "read")
    removed = folders.save(_edit(folder, scope=Scope()), folder.revision)
    _scan(scanner, removed)
    back = folders.save(_edit(removed, scope=Scope(mode="all")), removed.revision)
    _scan(scanner, back)
    assert folders.summary(back.uid).unread == 0
    draft = _edit(back, independent=False)
    assert scanner.scan(ScanRequest(mode="preview", draft=draft), None, 20).unread_groups == 1
    shared = folders.save(draft, back.revision)
    _scan(scanner, shared)
    assert folders.summary(back.uid).unread == 1
    private = folders.save(_edit(shared, independent=True), shared.revision)
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="read"), [uid]), True, uuid4())
    _scan(scanner, private)
    assert folders.summary(private.uid).unread == 1


def test_expired_copy_keeps_other_collection_proof(stores: tuple) -> None:
    """Undo preserves separate feeds and requires at least one still-proven authorized link."""
    db, collections, service, feed = stores
    db.update_source(1, {"settings_json": '{"retention":{"max_items":1}}'})
    duplicate = UUID(_feed(db, "another").uid)
    folder = _folder(db)
    first = service.register(feed, ARTICLE, monitor_uid=None)
    other = service.register(duplicate, ARTICLE, monitor_uid=None)
    sync = ReadingSync(db, collections)
    _scan(FolderScanner(db, collections), folder)
    filing = FilingService(db, collections)
    selection = sync.freeze(SelectionIntent(action="read", origin="source"), [first, other])
    batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    assert batch.source_count == 2 and batch.article_count == 1
    service.register(feed, {**ARTICLE, "guid": "new", "url": "https://example.org/new"}, monitor_uid=None)
    assert filing.history(folder.uid)[0].skipped[first] == "expired"
    result = filing.undo(batch.uid, folder_uid=folder.uid)
    assert result.skipped == (first,) and set(result.changed) == {other, *batch.article_uids}
    assert not collections.get_content_item(1).is_read


def test_newer_manual_unread_during_delayed_handoff(
    stores: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale original decision cannot dispatch after an out-of-band source change."""
    db, _, _, feed = stores
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "pending.db"))
    service = delivery.DeliveryService(db, collections)
    folder = _folder(db)
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    _scan(FolderScanner(db, collections), folder)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [entry])
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    assert batch.pending
    db.update_item_flags(1, is_read=False)
    assert sync.retry_pending(10) == 1
    assert not collections.get_content_item(1).is_read


def test_paused_boundary_and_undo(stores: tuple) -> None:
    """Pause rolls the authority forward while existing reversible decisions survive."""
    from tldw_Server_API.app.core.DB_Management.folder_filing import FilingStore
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import next_reader_sequence

    db, collections, service, feed = stores
    folder = _folder(db)
    scanner = FolderScanner(db, collections)
    original = service.register(feed, ARTICLE, monitor_uid=None)
    _scan(scanner, folder)
    filing = FilingService(db, collections)
    sync = ReadingSync(db, collections)
    selection = sync.freeze(SelectionIntent(action="read", origin="source"), [original])
    batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    with db.transaction() as conn:
        FilingStore(db, conn).pause(folder.uid, True, next_reader_sequence(db, conn))
    assert len(filing.undo(batch.uid).changed) == 2
    missed = service.register(
        feed, {**ARTICLE, "url": "https://example.org/missed", "guid": "missed"}, monitor_uid=None
    )
    _scan(scanner, folder)
    late = sync.freeze(SelectionIntent(action="read", origin="source"), [missed])
    with pytest.raises(FolderConflict):
        filing.file(late, folder_uid=folder.uid, preview_uid=None)
    with db.transaction() as conn:
        FilingStore(db, conn).pause(folder.uid, False, next_reader_sequence(db, conn))
    assert not filing.file(late, folder_uid=folder.uid, preview_uid=None).eligible
    assert not db.get_item(2).is_read


def test_reversible_protected_article(stores: tuple) -> None:
    """A confirmed override restores protection when its final contribution is undone."""
    db, collections, service, feed = stores
    uid = service.register(feed, ARTICLE, monitor_uid=None)
    sync = ReadingSync(db, collections)
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), [uid]), False, uuid4())
    folder = _folder(db)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    preview = _scan(scanner, folder, "preview")
    filing = FilingService(db, collections)
    batch = filing.confirm(folder.uid, preview.snapshot_uid, include_protected=True)
    filing.undo(batch.uid)
    after = _scan(scanner, folder, "preview")
    assert after.protected_articles == after.protected_sources == 1


def test_late_input_inherits_shared_when_it_first_qualifies(stores: tuple) -> None:
    """Supplying a missing input changes eligibility and cannot authorize delivery effects."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add

    db, collections, _, _ = stores
    folder = _folder(db, independent=True)
    entry = _add(db, db.get_source(1), "")
    db.update_item_flags(entry.id, is_read=True)
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(entry.uid, {"title": "Article"})
    db.update_item_flags(entry.id, is_read=False)
    _scan(FolderScanner(db, collections), folder)
    row = FolderService(db).page(folder.uid, None, False, 10).groups[0].representative
    assert row.local_read and not row.shared_read


@pytest.mark.parametrize("delete_first", [False, True])
def test_disconnected_older_batch_no_longer_contributes(stores: tuple, delete_first: bool) -> None:
    """Only a surviving verified copy can continue to justify an article clearance."""
    db, collections, service, feed = stores
    db.update_source(1, {"settings_json": '{"retention":{"max_items":1}}'})
    duplicate = UUID(_feed(db, "new_feed").uid)
    first, second = _folder(db), _folder(db)
    a = service.register(feed, ARTICLE, monitor_uid=None)
    b = service.register(duplicate, ARTICLE, monitor_uid=None)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    for folder, uid in ((first, a), (second, b)):
        _scan(FolderScanner(db, collections), folder)
        selection = sync.freeze(SelectionIntent(action="read", origin="source"), [uid])
        current = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    service.register(feed, {**ARTICLE, "guid": "next", "url": "https://example.org/next"}, monitor_uid=None)
    if delete_first:
        FolderService(db).delete(first.uid, first.revision, filing.history(first.uid)[0].uid)
    else:
        assert filing.history(first.uid)[0].skipped[UUID(collections.get_content_item(1).uid)] == "disconnected"
    filing.undo(current.uid)
    assert not collections.get_content_item(1).is_read


def test_saved_preview_bound_to_exact_draft_and_owner(stores: tuple) -> None:
    """Even an identical edit preview cannot authorize the saved-folder filing action."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import ScanRequest
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    db, collections, service, feed = stores
    service.register(feed, ARTICLE, monitor_uid=None)
    folder = _folder(db)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    filing = FilingService(db, collections)
    preview = scanner.scan(ScanRequest(mode="preview", draft=_edit(folder)), None, 20)
    with pytest.raises(FolderConflict):
        filing.confirm(folder.uid, preview.snapshot_uid)
    preview = _scan(scanner, folder, "preview")
    batch = filing.confirm(folder.uid, preview.snapshot_uid)
    assert batch.source_count == batch.article_count == 1
    other = WatchlistsDatabase(125, backend=db.backend)
    backfill_reader(other, limit=1)
    with pytest.raises(KeyError):
        FilingService(other, CollectionsDatabase.from_backend(other.user_id, db.backend)).undo(batch.uid)
    with pytest.raises(KeyError):
        filing.undo(batch.uid, folder_uid=uuid4())
    assert len(filing.undo(batch.uid, folder_uid=folder.uid).changed) == 2


def test_bounded_affected_targets(stores: tuple) -> None:
    """Never expand a history page into all the retained articles on that operation."""
    db, collections, service, feed = stores
    folder = _folder(db)
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    _scan(FolderScanner(db, collections), folder)
    filing = FilingService(db, collections)
    selection = ReadingSync(db, collections).freeze(SelectionIntent(origin="source", action="read"), [entry])
    batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    first = filing.detail(folder.uid, batch.uid, limit=1)
    second = filing.detail(folder.uid, batch.uid, limit=1, offset=first.next_offset)
    assert first.next_offset == 1 and second.next_offset is None
    assert first.source_count == first.article_count == 1
    assert set(first.eligible + second.eligible) == set(batch.eligible)


@pytest.mark.parametrize("separate", [False, True])
def test_worker_publishes_once_under_live_claim(
    stores: tuple, tmp_path: Path, separate: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lost final fence rolls back publication and effects, including a queued handoff."""
    from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs, LeaseLost
    from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take

    db, collections, service, feed = stores
    if separate:
        collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "other.db"))
        service = delivery.DeliveryService(db, collections)
    folder = _folder(db)
    service.register(feed, ARTICLE, monitor_uid=None)
    jobs = FolderJobs(db)
    claim = jobs.claim(_take(jobs.manager, "publishing"))
    assert claim.batch(collections).state == "ready"
    publish = FilingService.publish

    def lose_claim(self: FilingService, *args: object) -> UUID | None:
        batch = publish(self, *args)
        claim.lost.set()
        return batch

    with monkeypatch.context() as patch:
        patch.setattr(FilingService, "publish", lose_claim)
        with pytest.raises(LeaseLost):
            claim.publish(collections)
    filing = FilingService(db, collections)
    assert not filing.history(folder.uid) and not filing.sync.retry_pending(10)
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    assert FolderService(db).get(folder.uid).active_revision is None
    claim.lost.clear()
    assert claim.publish(collections)
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read
    (batch,) = filing.history(folder.uid)
    assert len(filing.undo(batch.uid).changed) == 2
    followup = _request(folder, "rebuild")
    jobs.enqueue(followup)
    again = jobs.claim(_take(jobs.manager, "rebuild"))
    assert again.batch(collections).state == "ready"
    assert again.batch(collections).state == "published"
    assert len(filing.history(folder.uid)) == 1
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read


@pytest.fixture
def separate_stores(stores: tuple, tmp_path: Path) -> tuple:
    """Use one owner's independent content transactions without network access."""
    db, _, _, feed = stores
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "other.db"))
    return db, collections, delivery.DeliveryService(db, collections), feed


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("late_copy", [True, False])
def test_pending_manual_reserves_counterpart(
    separate_stores: tuple, monkeypatch: pytest.MonkeyPatch, direct: bool, late_copy: bool
) -> None:
    """Neither a published match nor a new copy can displace a committed manual unread."""
    db, collections, service, feed = separate_stores
    duplicate = UUID(_feed(db, "duplicate").uid)
    folder = _folder(db)
    uid = service.register(feed, ARTICLE, monitor_uid=None)
    article = UUID(collections.get_content_item(1).uid)
    sync = ReadingSync(db, collections)
    intent = SelectionIntent(origin="collections" if direct else "source", action="unread")
    snapshot = sync.freeze(intent, [article if direct else uid])
    op = uuid4()
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        assert sync.apply_linked(snapshot, False, op).pending
    targets = [uid]
    if late_copy:
        targets.append(service.register(duplicate, ARTICLE, monitor_uid=None))
    _scan(FolderScanner(db, collections), folder)
    filing = FilingService(db, collections)
    automatic = sync.freeze(SelectionIntent(origin="source", action="read"), targets)
    batch = filing.file(automatic, folder_uid=folder.uid, preview_uid=None)
    assert batch.skipped[uid if direct else article] == "manual_pending"
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    if late_copy:
        assert db.get_item(2).is_read
    assert sync.retry_pending(10) == 1
    replay = sync.apply_linked(snapshot, False, op)
    assert not replay.skipped and not replay.pending
    assert db.get_item(1).read_origin == "manual" and collections.get_content_item(1).read_version == 1


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("second_only", [False, True])
def test_pending_article_contributions_are_per_target(
    separate_stores: tuple, monkeypatch: pytest.MonkeyPatch, reverse: bool, second_only: bool
) -> None:
    """Overlapping X remains clear even when Y failed or when both writes to X were delayed."""
    db, collections, service, feed = separate_stores
    first, second = _folder(db), _folder(db)
    x = service.register(feed, ARTICLE, monitor_uid=None)
    y = service.register(feed, {**ARTICLE, "guid": "other", "url": "https://example.org/other"}, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    for folder in (first, second):
        _scan(scanner, folder)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [x])
    with monkeypatch.context() as patch:
        if not second_only:
            patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        a = filing.file(selection, folder_uid=first.uid, preview_uid=None)
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        b = filing.file(
            sync.freeze(SelectionIntent(origin="source", action="read"), [x, y]),
            folder_uid=second.uid,
            preview_uid=None,
        )
    if not second_only:
        assert sync.retry_pending(10) == 2
    assert collections.get_content_item(1).read_version == 1
    earlier, later = (b, a) if reverse else (a, b)
    filing.undo(earlier.uid)
    assert collections.get_content_item(1).is_read and db.get_item(1).is_read
    sync.retry_pending(10)
    filing.undo(later.uid)
    assert not collections.get_content_item(1).is_read and not db.get_item(1).is_read
    assert not collections.get_content_item(2).is_read


def test_delete_keeps_overlapping_decisions(stores: tuple) -> None:
    """Deleting a folder keeps its contribution after the other folder is undone."""
    db, collections, service, feed = stores
    first, second = _folder(db), _folder(db)
    uid = service.register(feed, ARTICLE, monitor_uid=None)
    filing = FilingService(db, collections)
    selection = ReadingSync(db, collections).freeze(SelectionIntent(origin="source", action="read"), [uid])
    for folder in (first, second):
        _scan(FolderScanner(db, collections), folder)
        batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    FolderService(db).delete(first.uid, first.revision, filing.history(first.uid)[0].uid)
    assert not filing.undo(batch.uid).changed
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read


def test_deletion_waits_for_durable_undo_after_rollout_removal(
    separate_stores: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn off new automation without cancelling a promised split-store restoration."""
    db, collections, service, feed = separate_stores
    folder = _folder(db)
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    _scan(FolderScanner(db, collections), folder)
    filing = FilingService(db, collections)
    selection = filing.sync.freeze(SelectionIntent(origin="source", action="read"), [entry])
    batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        assert filing.undo(batch.uid).pending
    folders = FolderService(db)
    with pytest.raises(FolderConflict, match="filing_undo_pending"):
        folders.delete(folder.uid, folder.revision, batch.uid)
    monkeypatch.delenv("WATCHLISTS_SMART_FOLDER_USERS")
    assert filing.sync.retry_pending(10) == 1
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    folders.delete(folder.uid, folder.revision, batch.uid)


def test_unrelated_enrichment_preserves_first_qualifying_input(stores: tuple) -> None:
    """A summary supplied after manual unread cannot change inheritance of a title match."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add

    db, collections, _, _ = stores
    folder = _folder(db, independent=True)
    entry = _add(db, db.get_source(1), "")
    db.update_item_flags(entry.id, is_read=True)
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(entry.uid, {"title": "Article"})
    db.update_item_flags(entry.id, is_read=False)
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(entry.uid, {"summary": "Later summary"})
    _scan(FolderScanner(db, collections), folder)
    assert FolderService(db).summary(folder.uid).unread == 0


def test_draft_expanding_history_uses_proposed_eligibility(stores: tuple) -> None:
    """A previous future-only cutoff did not make a historical entry eligible."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import History, ScanRequest
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    db, collections, service, feed = stores
    service.register(feed, ARTICLE, monitor_uid=None)
    folders = FolderService(db)
    folder = folders.save(
        FolderDraft(
            name="Future",
            independent=True,
            scope=Scope(mode="all"),
            rule=_rule("Article"),
            history=History(mode="future"),
        ),
        None,
    )
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    db.update_item_flags(1, is_read=True)
    draft = _edit(folder, history=History())
    preview = scanner.scan(ScanRequest(mode="preview", draft=draft), None, 10)
    assert preview.matched == 1 and preview.unread_groups == 0
    saved = folders.save(draft, folder.revision)
    _scan(scanner, saved)
    assert folders.summary(folder.uid).unread == preview.unread_groups


def test_confirmation_pages_skipped_and_pending_together(
    separate_stores: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All returned IDs, including pending and skipped, belong to the same bounded window."""
    db, collections, service, feed = separate_stores
    ids = [
        service.register(feed, {**ARTICLE, "guid": f"item{n}", "url": f"https://example.org/{n}"}, monitor_uid=None)
        for n in range(4)
    ]
    sync = ReadingSync(db, collections)
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), ids[:2]), False, uuid4())
    folder = _folder(db)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    preview = _scan(scanner, folder, "preview")
    filing = FilingService(db, collections)
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        batch = filing.confirm(folder.uid, preview.snapshot_uid)
    offset = 0
    seen = set()
    while offset is not None:
        page = filing.detail(folder.uid, batch.uid, limit=1, offset=offset)
        visible = set(page.entry_uids + page.article_uids + page.pending + page.eligible).union(page.skipped)
        assert len(visible) == 1 and seen.isdisjoint(visible)
        seen.update(visible)
        offset = page.next_offset
    assert len(seen) == batch.target_count == 8
    assert batch.skipped_count == 4 and batch.pending_count == 2


@pytest.mark.parametrize("invalidate", [False, True])
def test_retry_rechecks_pending_human_choice(
    separate_stores: tuple, monkeypatch: pytest.MonkeyPatch, invalidate: bool
) -> None:
    """A later manual action on another feed outranks an earlier pending filing unless superseded."""
    db, collections, service, feed = separate_stores
    duplicate = UUID(_feed(db, "late").uid)
    folder = _folder(db)
    first = service.register(feed, ARTICLE, monitor_uid=None)
    other = service.register(duplicate, ARTICLE, monitor_uid=None)
    _scan(FolderScanner(db, collections), folder)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    snapshot = sync.freeze(SelectionIntent(origin="source", action="read"), [first])
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        batch = filing.file(snapshot, folder_uid=folder.uid, preview_uid=None)
        assert batch.pending_count == 1
        manual = sync.freeze(SelectionIntent(origin="source", action="unread"), [other])
        assert sync.apply_linked(manual, False, uuid4()).pending
    if invalidate:
        db.update_item_flags(2, is_read=True)
    assert ReadingSync(db, collections).retry_pending(10) == 2
    assert collections.get_content_item(1).is_read == invalidate
    assert collections.get_content_item(1).read_version == 1
    assert not filing.detail(folder.uid, batch.uid).pending_count


@pytest.mark.parametrize("change", ["none", "x_only", "paused", "edited", "manual", "pending_manual", "preference"])
def test_undo_between_competing_handoffs(separate_stores: tuple, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """Undo before the second retry counts only an authorized contribution to the same article."""
    from tldw_Server_API.app.core.DB_Management.folder_filing import FilingStore
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import next_reader_sequence
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    db, collections, service, feed = separate_stores
    duplicate_feed = UUID(_feed(db, "late").uid)
    first, second = _folder(db), _folder(db)
    x = service.register(feed, ARTICLE, monitor_uid=None)
    y = service.register(feed, {**ARTICLE, "guid": "y", "url": "https://example.org/y"}, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    for folder in (first, second):
        _scan(scanner, folder)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        a = filing.file(
            sync.freeze(SelectionIntent(origin="source", action="read"), [x]), folder_uid=first.uid, preview_uid=None
        )
        b = filing.file(
            sync.freeze(SelectionIntent(origin="source", action="read"), [x] if change == "x_only" else [x, y]),
            folder_uid=second.uid,
            preview_uid=None,
        )
    assert sync.retry_pending(1) == 1
    assert collections.get_content_item(1).is_read and not collections.get_content_item(2).is_read
    if change == "paused":
        with db.transaction() as conn:
            FilingStore(db, conn).pause(second.uid, True, next_reader_sequence(db, conn))
    elif change == "edited":
        FolderService(db).save(_edit(second, rule=_rule("unrelated")), second.revision)
    elif change == "manual":
        sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), [x]), False, uuid4())
    elif change == "pending_manual":
        duplicate = service.register(duplicate_feed, ARTICLE, monitor_uid=None)
        with monkeypatch.context() as patch:
            patch.setattr(ReadingSync, "_attempt", lambda *args: None)
            manual = sync.freeze(SelectionIntent(origin="source", action="unread"), [duplicate])
            assert sync.apply_linked(manual, False, uuid4()).pending
    elif change == "preference":
        sync.set_preference("watchlists_only", 0)
    filing.undo(a.uid)
    assert collections.get_content_item(1).is_read == (change in ("none", "x_only", "preference", "pending_manual"))
    assert not collections.get_content_item(2).is_read
    if change in ("none", "x_only", "pending_manual"):
        assert filing.detail(second.uid, b.uid).pending_count == {"none": 1, "x_only": 0, "pending_manual": 2}[change]
    assert sync.retry_pending(10) == {"x_only": 0, "pending_manual": 2}.get(change, 1)
    assert collections.get_content_item(1).is_read == (change in ("none", "x_only", "preference"))
    if change in ("none", "x_only"):
        assert collections.get_content_item(1).read_version == 1
    assert collections.get_content_item(2).is_read == (change in ("none", "manual", "pending_manual"))
    filing.undo(b.uid)
    assert collections.get_content_item(1).is_read == (change == "preference")


def test_delayed_input_after_empty_to_null(stores: tuple) -> None:
    """A missing-to-missing update must not consume the title's availability boundary."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add

    db, collections, _, _ = stores
    folder = _folder(db, independent=True)
    entry = _add(db, db.get_source(1), "")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(entry.uid, {"summary": "first"})
    assert db.get_item(entry.id).title is None
    db.update_item_flags(entry.id, is_read=True)
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(entry.uid, {"title": "Article"})
    db.update_item_flags(entry.id, is_read=False)
    _scan(FolderScanner(db, collections), folder)
    row = FolderService(db).page(folder.uid, None, False, 10).groups[0].representative
    assert row.local_read and not row.shared_read
