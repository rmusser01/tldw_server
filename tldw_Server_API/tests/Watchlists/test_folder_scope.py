"""Smart Folder boundaries follow owned source identities and uninterrupted eligibility."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.smart_folders import Folder, FolderDraft, History, Rule, Scope
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict, eligibility, get_folder
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import SourceRow, WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.tests.Watchlists.test_reader_delivery import _monitor, _store
from tldw_Server_API.tests.Watchlists.test_reader_identity import _entry, _job, _source

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WatchlistsDatabase:
    """Use a migrated temporary owner with no real subscriptions."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    database = WatchlistsDatabase(124, backend=_store(tmp_path / "scope.db"))
    backfill_reader(database, limit=1)
    return database


def test_empty_scope_is_not_global(db: WatchlistsDatabase) -> None:
    """An overlapping selection shrinks to nothing without silently becoming all."""
    service = FolderService(db)
    first, second = _source(db, "first"), _source(db, "second")
    a, b = UUID(first.uid), UUID(second.uid)
    watchlist = db.get_watchlist(db.list_source_watchlist_ids(first.id)[0])
    group = db.create_group("Group", None, None)
    db.set_source_groups(first.id, [group.id])
    db.set_source_groups(second.id, [group.id])
    selected = Scope(watchlist_uids=[watchlist.uid], group_uids=[group.uid], source_uids=[a])
    resolved = service.resolve_scope(selected)
    assert resolved == {a, b}
    db.set_source_groups(first.id, [])
    db.set_source_groups(second.id, [])
    db.delete_watchlist(watchlist.id)
    resolved = service.resolve_scope(selected.model_copy(update={"source_uids": frozenset()}))
    assert resolved == set()
    assert service.resolve_scope(Scope()) == set()
    assert service.resolve_scope(Scope(mode="all")) == {a, b}


def _rule(text: str = "physics") -> Rule:
    """Use a deterministic title rule."""
    return Rule.model_validate({"type": "predicate", "field": "title", "operator": "contains", "value": text})


def _draft(scope: Scope) -> FolderDraft:
    """Create a new client-authored definition."""
    return FolderDraft(name="Research", scope=scope, rule=_rule())


def _edit(folder: Folder, **fields: object) -> FolderDraft:
    """Round-trip only fields the client may edit."""
    draft = folder.model_dump(mode="json", include=set(FolderDraft.model_fields))
    return FolderDraft.model_validate({**draft, **fields})


def test_rejoin_between_scans(db: WatchlistsDatabase) -> None:
    """A monitor change is irrelevant, a complete break is a new period."""
    source = _source(db, "shared")
    uid = UUID(source.uid)
    group = db.create_group("Dynamic", None, None)
    second = db.create_group("Other", None, None)
    service = FolderService(db)
    folder = service.save(_draft(Scope(group_uids=[group.uid, second.uid])), None)
    assert eligibility(db, folder.uid) == {}
    db.set_source_groups(source.id, [group.id])
    initial = eligibility(db, folder.uid)[uid]
    version = service.get(folder.uid).scope_version
    assert initial.entered_seq > folder.cutoff_seq
    _monitor(db, source, "one", "include")
    _monitor(db, source, "two", "exclude")
    db.set_source_groups(source.id, [group.id, second.id])
    db.set_source_groups(source.id, [second.id])
    assert service.get(folder.uid).scope_version == version
    assert eligibility(db, folder.uid) == {uid: initial}
    db.set_source_groups(source.id, [])
    db.set_source_groups(source.id, [second.id])
    rejoined = eligibility(db, folder.uid)[uid]
    assert rejoined.period == initial.period + 1
    assert rejoined.entered_seq > initial.entered_seq
    assert service.get(folder.uid).scope_version > version
    db.delete_group(second.id)
    replacement = db.create_group("Replacement", None, None)
    db.set_source_groups(source.id, [replacement.id])
    assert eligibility(db, folder.uid) == {}


def test_watchlist_restore_and_overlapping_selector(db: WatchlistsDatabase) -> None:
    """One stable path preserves eligibility through Watchlist removal."""
    first, second = _source(db, "first"), _source(db, "second")
    a, b = UUID(first.uid), UUID(second.uid)
    watchlist = db.get_watchlist(db.list_source_watchlist_ids(first.id)[0])
    service = FolderService(db)
    folder = service.save(_draft(Scope(watchlist_uids=[watchlist.uid], source_uids=[a])), None)
    db.add_source_to_watchlist(watchlist.id, second.id)
    before = eligibility(db, folder.uid)
    assert set(before) == {a, b}
    db.delete_watchlist(watchlist.id)
    assert eligibility(db, folder.uid) == {a: before[a]}
    db.restore_watchlist(watchlist.id)
    restored = eligibility(db, folder.uid)
    assert restored[a] == before[a]
    assert restored[b].period == before[b].period + 1
    db.remove_source_from_watchlist(watchlist.id, second.id)
    db.add_source_to_watchlist(watchlist.id, second.id)
    assert eligibility(db, folder.uid)[b].period == restored[b].period + 1


def test_edit_scope_while_sources_overlap(db: WatchlistsDatabase) -> None:
    """Selector edits and relation edits follow the same continuity rules."""
    service = FolderService(db)
    source = _source(db, "first")
    uid = UUID(source.uid)
    selected = Scope(source_uids=[uid, uid])
    folder = service.save(_draft(selected), None)
    assert Folder.model_validate(folder.model_dump(mode="json")) == folder
    first = eligibility(db, folder.uid)[uid]
    all_sources = service.save(_edit(folder, scope=Scope(mode="all")), folder.revision)
    assert eligibility(db, folder.uid)[uid] == first
    empty = service.save(_edit(all_sources, scope=Scope()), all_sources.revision)
    restored = service.save(_edit(empty, scope=selected), empty.revision)
    assert eligibility(db, folder.uid)[uid].period == first.period + 1
    assert restored.cutoff_seq == folder.cutoff_seq
    assert get_folder(db, folder.uid, revision=folder.revision) == folder


def test_restore_and_endpoint_replacement(db: WatchlistsDatabase) -> None:
    """Only a verified restoration can recover an explicit selector."""
    service = FolderService(db)
    all_sources = service.save(_draft(Scope(mode="all")), None)
    source = _source(db, "first")
    uid = UUID(source.uid)
    folder = service.save(_draft(Scope(source_uids=[uid])), None)
    first = eligibility(db, folder.uid)[uid]
    db.delete_source_reversible(source.id, undo_window_seconds=600)
    assert eligibility(db, folder.uid) == {}
    assert db.restore_source(source.id).uid == source.uid
    assert eligibility(db, folder.uid)[uid].period == first.period + 1
    replacement = db.update_source(source.id, {"url": "https://example.org/replacement"})
    assert eligibility(db, folder.uid) == {}
    assert set(eligibility(db, all_sources.uid)) == {UUID(replacement.uid)}
    db.delete_source(source.id)
    assert eligibility(db, all_sources.uid) == {}


@pytest.mark.parametrize("relation", ["watchlist", "group", "clear_groups", "remove_watchlist"])
def test_stale_relationship_cannot_overwrite_replacement(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch, relation: str
) -> None:
    """Replace the endpoint and establish a new path just after the first writer's lookup."""
    source = _source(db, "before")
    watchlist = db.get_watchlist(db.list_source_watchlist_ids(source.id)[0])
    group = db.create_group("Reused", None, None)
    use_group = relation in {"group", "clear_groups"}
    scope = Scope(group_uids=[group.uid]) if use_group else Scope(watchlist_uids=[watchlist.uid])
    service = FolderService(db)
    folder = service.save(_draft(scope), None)
    concurrent = WatchlistsDatabase(db.user_id, backend=db.backend)
    lookup = db.get_source

    def replace_after_lookup(source_id: int) -> SourceRow:
        """Finish a separate committed change before returning the obsolete identity."""
        stale = lookup(source_id)
        concurrent.update_source(source_id, {"url": "https://example.org/new-feed.xml"})
        if use_group:
            concurrent.set_source_groups(source_id, [group.id])
        else:
            concurrent.add_source_to_watchlist(watchlist.id, source_id)
        return stale

    with monkeypatch.context() as patch:
        patch.setattr(db, "get_source", replace_after_lookup)
        with pytest.raises(KeyError, match="source_not_found"):
            if use_group:
                db.set_source_groups(source.id, [group.id] if relation == "group" else [])
            elif relation == "watchlist":
                db.add_source_to_watchlist(watchlist.id, source.id)
            else:
                db.remove_source_from_watchlist(watchlist.id, source.id)
    current = db.get_source(source.id)
    assert current.uid != source.uid
    assert service.resolve_scope(scope) == set(eligibility(db, folder.uid)) == {UUID(current.uid)}


def test_deleted_watchlist_cannot_accept_delayed_add(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restoring a Watchlist must not expose a link added after its deletion."""
    source = _source(db, "original")
    watchlist = db.create_watchlist(name="Target")
    lookup = db.get_source

    def delete_target(source_id: int) -> SourceRow:
        """Delete the Watchlist between lookup and the write transaction."""
        db.delete_watchlist(watchlist.id)
        return lookup(source_id)

    with monkeypatch.context() as patch:
        patch.setattr(db, "get_source", delete_target)
        with pytest.raises(KeyError, match="watchlist_not_found"):
            db.add_source_to_watchlist(watchlist.id, source.id)
    db.restore_watchlist(watchlist.id)
    assert watchlist.id not in db.list_source_watchlist_ids(source.id)


def test_recycled_group_rejects_pending_replacement(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replacing a group after validation cannot redirect membership to its new occupant."""
    source = _source(db, "old-group")
    retained = db.create_group("Retained", None, None)
    target = db.create_group("Deleted", None, None)
    db.set_source_groups(source.id, [retained.id])
    validate = db._validate_group_ids_for_user

    def replace_group(group_ids: list[int]) -> dict[int, str]:
        """Return a validated selection after another writer recycles the target."""
        validated = validate(group_ids)
        db.delete_group(target.id)
        assert db.create_group("Replacement", None, None).id == target.id
        return validated

    with monkeypatch.context() as patch:
        patch.setattr(db, "_validate_group_ids_for_user", replace_group)
        with pytest.raises(ValueError, match="group_not_found"):
            db.set_source_groups(source.id, [target.id])
    assert db.get_source_group_ids(source.id) == [retained.id]


def test_resubscribe_merges_groups_while_replacement_is_exact(db: WatchlistsDatabase) -> None:
    """A duplicate subscription adds paths, whereas a group editor replaces the whole set."""
    first, second = [db.create_group(name, None, None) for name in ("One", "Two")]
    feed = {"name": "Same", "url": "https://example.org/shared-feed", "source_type": "rss"}
    source = db.create_source(**feed, group_ids=[first.id])
    repeated = db.create_source(**feed, group_ids=[second.id, second.id])
    assert source.uid == repeated.uid and not repeated.was_created
    assert db.get_source_group_ids(source.id) == [first.id, second.id]
    assert db.set_source_groups(source.id, [second.id, second.id]) == [second.id]
    assert db.get_source_group_ids(source.id) == [second.id]


@pytest.mark.parametrize("removal", ["group", "source", "reversible", "endpoint"])
def test_removal_serializes_before_mutation(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch, removal: str
) -> None:
    """Take the owner lock first and use the same boundary for invalidation and departure."""
    source = _source(db, "locked")
    group = db.create_group("Target", None, None)
    db.set_source_groups(source.id, [group.id])
    service = FolderService(db)
    folder = service.save(_draft(Scope(group_uids=[group.uid])), None)
    execute = db.backend.execute
    locks: list[tuple[Any, int]] = []
    invalidations: list[int] = []

    def record_order(query: str, params: Any = None, connection: Any = None) -> Any:
        """Observe actual writes since SQLite alone serializes even incorrectly ordered transactions."""
        statement = query.strip()
        if statement.startswith(("DELETE FROM groups ", "DELETE FROM sources ", "DELETE FROM source_groups ")):
            assert locks and locks[0][0] is connection, "relationship mutation preceded the owner lock"
        result = execute(query, params, connection=connection)
        if statement.startswith("UPDATE watchlist_reader_owners SET last_seq"):
            locks.append((connection, result.scalar))
        if statement.startswith("INSERT INTO reader_invalidations"):
            invalidations.append(params[2])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(db.backend, "execute", record_order)
        if removal == "group":
            assert db.delete_group(group.id)
        elif removal == "source":
            assert db.delete_source(source.id)
        elif removal == "reversible":
            assert db.delete_source_reversible(source.id, undo_window_seconds=60)[0]
        else:
            db.update_source(source.id, {"url": "https://example.org/new.xml"})
    assert [seq for _, seq in locks] == invalidations == [service.get(folder.uid).scope_version]
    assert eligibility(db, folder.uid) == {}


def test_creation_and_restore_lock_before_inserting_source(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both writers can contend on the same unique feed URL, so they must take locks in the same order."""
    execute = db.backend.execute
    locked = []

    def check_insert(query: str, params: Any = None, connection: Any = None) -> Any:
        """Verify the owner lock is held before a new or restored URL becomes reserved."""
        result = execute(query, params, connection=connection)
        if query.strip().startswith("UPDATE watchlist_reader_owners SET last_seq"):
            locked.append(connection)
        if query.strip().startswith("INSERT INTO sources "):
            assert locked and locked[-1] is connection
        return result

    with monkeypatch.context() as patch:
        patch.setattr(db.backend, "execute", check_insert)
        source = _source(db, "url")
        db.delete_source_reversible(source.id, undo_window_seconds=60)
        locked.clear()
        assert db.restore_source(source.id).uid == source.uid


def test_cutoffs_immutable_revisions_and_optimistic_save(db: WatchlistsDatabase) -> None:
    """History windows outlive edits. Filing requires the current effective revision."""
    service = FolderService(db)
    first = service.save(_draft(Scope(mode="all")), None)
    assert first.owner == db.user_id
    assert first.revision == first.rule_revision == 1
    assert first.active_revision is None and first.filing_from_seq is None
    enabled = service.save(_edit(first, file_on_match=True), first.revision)
    assert enabled.filing_from_seq > first.cutoff_seq
    renamed = service.save(_edit(enabled, name="New"), enabled.revision)
    assert renamed.revision > enabled.revision
    assert renamed.rule_revision == enabled.rule_revision
    assert renamed.filing_from_seq == enabled.filing_from_seq
    with pytest.raises(FolderConflict):
        service.save(_edit(enabled, name="Stale"), enabled.revision)
    changed = service.save(_edit(renamed, rule=_rule("astronomy")), renamed.revision)
    assert changed.rule_revision > renamed.rule_revision
    assert changed.filing_from_seq > renamed.filing_from_seq
    disabled = service.save(_edit(changed, file_on_match=False), changed.revision)
    assert disabled.filing_from_seq is None
    restored = service.save(_edit(disabled, file_on_match=True), disabled.revision)
    assert restored.filing_from_seq > changed.filing_from_seq
    assert restored.cutoff_seq == first.cutoff_seq
    assert get_folder(db, first.uid, revision=enabled.revision) == enabled
    assert service.get(first.uid) == restored


def test_draft_edits_and_owner_validation(db: WatchlistsDatabase) -> None:
    """No client-minted identities, cross-owner definitions or foreign selectors."""
    service = FolderService(db)
    foreign = WatchlistsDatabase(125, backend=db.backend)
    backfill_reader(foreign, limit=1)
    feed = _source(foreign, "other")
    scope = Scope(source_uids=[feed.uid])
    assert service.resolve_scope(scope) == set()
    with pytest.raises(KeyError):
        service.save(_draft(scope), None)
    folder = service.save(_draft(Scope()), None)
    with pytest.raises(KeyError):
        FolderService(foreign).get(folder.uid)
    with pytest.raises(KeyError):
        FolderService(foreign).save(_edit(folder), folder.revision)
    with pytest.raises(ValueError):
        service.save(_edit(folder, uid=uuid4()), None)
    with pytest.raises(ValueError):
        service.save(_draft(Scope()), 1)
    with pytest.raises(ValidationError):
        Scope(mode="all", source_uids=[feed.uid])
    with pytest.raises(ValidationError):
        _edit(folder, rule={"type": "predicate", "field": "author", "operator": "contains", "value": "A"})
    with pytest.raises(KeyError):
        service.save(
            _edit(folder, rule={"type": "predicate", "field": "source_uid", "operator": "equals", "value": feed.uid}),
            folder.revision,
        )


def test_future_window_uses_arrivals_across_an_edit(db: WatchlistsDatabase) -> None:
    """Saving a name change never moves a future-only boundary or changes a read."""
    service = FolderService(db)
    feed = _source(db, "window")
    job = _job(db, feed)
    before = _entry(db, feed, job)
    draft = FolderDraft(name="New", scope=Scope(mode="all"), rule=_rule(), history=History(mode="future"))
    folder = service.save(draft, None)
    after = _entry(db, feed, job)
    edited = service.save(folder.model_copy(update={"name": "Renamed"}), folder.revision)
    assert before.arrival_seq < edited.cutoff_seq < after.arrival_seq
    assert not edited.history.includes(before.arrival_seq, datetime.fromisoformat(before.created_at), edited.cutoff_seq)
    assert edited.history.includes(after.arrival_seq, datetime.fromisoformat(after.created_at), edited.cutoff_seq)
    assert not db.get_item(before.id).is_read and not db.get_item(after.id).is_read


def test_save_requires_reader_cutover(db: WatchlistsDatabase) -> None:
    """A historical boundary cannot be captured before the owner's migration completes."""
    other = WatchlistsDatabase(125, backend=db.backend)
    with pytest.raises(RuntimeError, match="reader_not_ready"):
        FolderService(other).save(_draft(Scope()), None)


def test_dst_range_ends_exclusively_at_local_midnight(db: WatchlistsDatabase) -> None:
    """A spring-forward local day spans 23 hours. Only the old slice is limited."""
    eastern = ZoneInfo("America/New_York")
    history = History(
        mode="range", start=datetime(2026, 3, 8, tzinfo=eastern), end=datetime(2026, 3, 9, tzinfo=eastern)
    )
    service = FolderService(db)
    saved = service.save(FolderDraft(name="Spring", scope=Scope(), rule=_rule(), history=history), None)
    stored = service.get(saved.uid).history
    assert stored.start.utcoffset() == timedelta(0)
    assert stored.end - stored.start == timedelta(hours=23)
    cutoff = saved.cutoff_seq
    assert stored.includes(cutoff, stored.start, cutoff)
    assert not stored.includes(cutoff, stored.end, cutoff)
    assert not stored.includes(cutoff, stored.start - timedelta(seconds=1), cutoff)
    assert stored.includes(cutoff + 1, stored.end, cutoff)
    with pytest.raises(ValidationError):
        History(mode="range", start=stored.end, end=stored.start)
    with pytest.raises(ValidationError):
        History(mode="range", start=datetime(2026, 3, 8), end=stored.end)


@given(st.integers(min_value=1), st.integers(min_value=1))
def test_sequence_boundary_is_exclusive_for_future(arrival: int, cutoff: int) -> None:
    """An old publication date or clock skew cannot override ingestion order."""
    instant = datetime(1990, 1, 1, tzinfo=timezone.utc)
    assert History(mode="future").includes(arrival, instant, cutoff) == (arrival > cutoff)
    assert History().includes(arrival, instant, cutoff)
