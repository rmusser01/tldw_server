"""Durable manual Smart Folder corrections and original authority boundaries."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.smart_folders import History, Scope
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict, ScanStore
from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Embeddings.simplified_config import EmbeddingsConfig
from tldw_Server_API.app.core.Watchlists import delivery
from tldw_Server_API.app.core.Watchlists.filing import FilingService
from tldw_Server_API.app.core.Watchlists.folder_embeddings import EmbedEntry, EmbedRequest, FolderPermissions
from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs, dispatch_pending
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.app.services import smart_folder_jobs_worker as worker
from tldw_Server_API.tests.Watchlists.test_folder_api import FOLDERS, _selection
from tldw_Server_API.tests.Watchlists.test_folder_api import clients as clients
from tldw_Server_API.tests.Watchlists.test_folder_api import db as db
from tldw_Server_API.tests.Watchlists.test_folder_filing import _folder, _scan
from tldw_Server_API.tests.Watchlists.test_folder_filing import stores as stores
from tldw_Server_API.tests.Watchlists.test_folder_filing_api import _finish
from tldw_Server_API.tests.Watchlists.test_folder_grants import _approval, _claim, _transport
from tldw_Server_API.tests.Watchlists.test_folder_grants import registry as registry
from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
from tldw_Server_API.tests.Watchlists.test_folder_scan import _add, _request
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft, _edit, _rule
from tldw_Server_API.tests.Watchlists.test_folder_semantics import TOPIC, _topic
from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed, _store
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

pytestmark = pytest.mark.integration


def test_include_cannot_override_excluded_source(stores: tuple) -> None:
    """Reinstating an intentional match must not replay any automatic action."""
    db, collections, intake, feed = stores
    service = FolderService(db, collections)
    scanner = FolderScanner(db, collections)
    folder = service.save(_draft(Scope(mode="all")).model_copy(update={"file_on_match": True}), None)
    entry_uid = intake.register(feed, ARTICLE, monitor_uid=None)
    folder = service.set_exception(folder.uid, entry_uid, "include_entry", folder.revision)
    folder = service.set_exception(folder.uid, feed, "exclude_source", folder.revision)
    _finish(db, collections)
    member_ids = {row.entry_uid for row in scanner.members(folder.uid)}
    assert entry_uid not in member_ids
    items = {item.target_uid: item for item in service.exceptions(folder.uid).items}
    assert items[entry_uid].dormant_reason == "source_excluded"
    assert items[feed].dormant_reason is None
    folder = service.set_exception(folder.uid, feed, None, folder.revision)
    _finish(db, collections)
    service.rebuild(folder.uid)
    _finish(db, collections)
    member_ids = {row.entry_uid for row in scanner.members(folder.uid)}
    filed = len(FilingService(db, collections).history(folder.uid))
    assert entry_uid in member_ids and filed == 0
    (member,) = scanner.members(folder.uid)
    assert member.is_history and member.reasons[0].operator == "include_entry"
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read


def test_owner_revision_and_dormant_list(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """Only a retained owned entry can bypass the rule. Hiding a selector hides its labels."""
    http, foreign = clients
    service = FolderService(db)
    source, outside = _source(db, "inside"), _source(db, "outside")
    miss = _add(db, source, "Private title")
    other = _add(db, outside)
    ignored = _add(db, source, "ignored")
    db.update_item_flags(ignored.id, status="ignored")
    filtered = _add(db, source, "filtered", status="filtered")
    folder = service.save(_draft(Scope(source_uids=[source.uid])), None)
    url = f"{FOLDERS}/{folder.uid}/exceptions"
    target = f"{url}/{miss.uid}?expected_revision=1"
    include = {"kind": "include_entry"}
    assert foreign.get(url).status_code == 404
    assert foreign.put(target, json=include).status_code == 404
    for invalid in (other.uid, ignored.uid, filtered.uid, source.uid, uuid4()):
        assert http.put(f"{url}/{invalid}?expected_revision=1", json=include).status_code == 404
    assert http.put(target, json={"kind": "exclude_source"}).status_code == 404
    assert http.put(target, json={}).status_code == 422
    assert http.put(target, json={"kind": "include_group"}).status_code == 422
    assert http.put(target, json={**include, "ids": [other.uid]}).status_code == 422
    assert http.put(target, json=include).json()["revision"] == 2
    assert http.put(target, json={"kind": None}).status_code == 409
    assert http.get(url).json() == {
        "revision": 2,
        "scope_version": folder.scope_version,
        "next_offset": None,
        "next_cursor": None,
        "items": [
            {
                "dormant_reason": None,
                "target_uid": miss.uid,
                "source_uid": source.uid,
                "source_name": source.name,
                "title": "Private title",
                **include,
            }
        ],
    }
    draft = _edit(folder)
    sample = http.post(FOLDERS + "/preview", json=draft.model_dump(mode="json")).json()
    (row,) = sample["sample"]["results"]
    assert row["truth"] and row["reasons"][0]["field"] == "exception"
    assert sample["articles"][0]["reasons"] == row["reasons"]
    folder = service.save(_edit(folder, scope=Scope(source_uids=[outside.uid])), 2)
    (dormant,) = service.exceptions(folder.uid).items
    assert dormant.title is dormant.source_name is None
    assert dormant.dormant_reason == "unavailable"
    scanner = FolderScanner(db)
    _scan(scanner, folder)
    assert [str(row.entry_uid) for row in scanner.members(folder.uid)] == [other.uid]
    removed = http.put(f"{url}/{miss.uid}?expected_revision=3", json={"kind": None})
    assert removed.json()["revision"] == 4 and not http.get(url).json()["items"]
    service.delete(folder.uid, 4)
    assert http.get(url).status_code == 404


def test_inclusion_respects_history_and_survives_actual_edits(db: WatchlistsDatabase) -> None:
    """An exception predating a narrowed history must wait until its entry qualifies again."""
    service, scanner = FolderService(db), FolderScanner(db)
    source = _source(db, "retained")
    entry = UUID(_add(db, source, "History").uid)
    folder = service.save(_draft(Scope(mode="all")), None)
    folder = service.set_exception(folder.uid, entry, "include_entry", 1)
    folder = service.save(_edit(folder, rule=_rule("neutrinos"), history=History(mode="future")), 2)
    assert not _scan(scanner, folder).matched
    assert service.exceptions(folder.uid).items[0].title is None
    assert service.exceptions(folder.uid).items[0].dormant_reason == "outside_history"
    with pytest.raises(KeyError):
        service.set_exception(folder.uid, entry, "include_entry", 3)
    folder = service.save(_edit(folder, name="Restored", history=History()), 3)
    assert _scan(scanner, folder).matched == 1
    assert service.page(folder.uid, None, False, 10).groups[0].representative.reasons[0].operator == "include_entry"
    folder = service.set_exception(folder.uid, entry, "exclude_entry", 4)
    assert not scanner.members(folder.uid)
    assert _scan(scanner, folder, "preview").results[0].reasons[0].operator == "exclude_entry"
    folder = service.set_exception(folder.uid, entry, None, 5)
    assert not _scan(scanner, folder).matched


def test_staged_effects_cannot_recover_authority(stores: tuple) -> None:
    """An intervening exclusion fences only the affected entry in an outstanding full job."""
    db, collections, intake, feed = stores
    service = FolderService(db, collections)
    folder = _folder(db)
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    other = intake.register(feed, dict(ARTICLE, guid="next", url="https://example.org/next"), monitor_uid=None)
    staged = _claim(db)
    assert staged.batch(collections).matched == 2
    folder = service.set_exception(folder.uid, entry, "exclude_entry", 1)
    folder = service.set_exception(folder.uid, entry, None, 2)
    assert staged.publish(collections)
    members = FolderScanner(db).members(folder.uid)
    assert {r.entry_uid: r.is_history for r in members} == {entry: True, other: False}
    assert [db.get_item(i).is_read for i in (1, 2)] == [False, True]
    assert [collections.get_content_item(i).is_read for i in (1, 2)] == [False, True]


def test_exclusion_wins_over_staged_membership_and_preview(db: WatchlistsDatabase) -> None:
    """Publication rechecks every staged result and a preview cannot mix exception versions."""
    service, scanner = FolderService(db), FolderScanner(db)
    feed = _source(db, "pending")
    _add(db, feed)
    entry = _add(db, feed, "Physics2")
    folder = service.save(_draft(Scope(mode="all")), None)
    request = _request(folder, "preview")
    preview = scanner.scan(request, None, 1)
    staged = scanner.scan(_request(folder, "rebuild"), None, 10)
    assert staged.matched == 2
    folder = service.set_exception(folder.uid, UUID(entry.uid), "exclude_entry", 1)
    with pytest.raises(FolderConflict):
        scanner.scan(request, preview.next_cursor, 1)
    assert scanner.publish(staged.scan_uid)
    assert len(scanner.members(folder.uid)) == 1
    assert service.summary(folder.uid).unread == 1


def test_exception_cursor_survives_expiry(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """Removing a prior page under retention cannot hide a surviving correction."""
    http, other = clients
    service = FolderService(db)
    sources = [_source(db, label) for label in ("one", "two", "three", "four")]
    targets = sorted((_add(db, source).uid, source) for source in sources)
    folder = service.save(_draft(Scope(mode="all")), None)
    for target, _ in targets:
        folder = service.set_exception(folder.uid, UUID(target), "exclude_entry", folder.revision)
    url = f"{FOLDERS}/{folder.uid}/exceptions"
    first = http.get(url, params={"limit": 1}).json()
    assert first["items"][0]["target_uid"] == targets[0][0]
    params = {"cursor": first["next_cursor"], "limit": 1}
    expired, source = targets[0]
    _add(db, source, "Replacement")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).expire(source.uid, maximum=1, days=0)
    assert expired not in {str(item.target_uid) for item in service.exceptions(folder.uid).items}
    second = http.get(url, params=params).json()
    assert second["items"][0]["target_uid"] == targets[1][0]
    assert second["scope_version"] == first["scope_version"]
    assert other.get(url, params=params).status_code == 404
    assert http.get(url, params={**params, "offset": 1}).status_code == 422
    assert http.get(url, params={"cursor": "invalid"}).status_code == 422
    different = service.save(_draft(Scope(mode="all")), None)
    assert http.get(f"{FOLDERS}/{different.uid}/exceptions", params=params).status_code == 409
    service.set_exception(folder.uid, UUID(targets[1][0]), None, folder.revision)
    assert http.get(url, params=params).status_code == 409
    page = http.get(url, params={"limit": 1}).json()
    assert page["next_cursor"]
    db.delete_source(targets[2][1].id)
    assert http.get(url, params={"cursor": page["next_cursor"]}).status_code == 409


def test_replacement_retains_last_success_on_failure(db: WatchlistsDatabase) -> None:
    """A failed rule edit keeps the prior publication date, results and safe recovery reason."""
    service = FolderService(db)
    _add(db, _source(db, "old"))
    folder = service.save(_draft(Scope(mode="all")), None)
    _finish(db)
    previous = service.summary(folder.uid)
    assert previous.health.complete and previous.health.last_success_at
    service.save(_edit(folder, rule=_rule("miss")), 1)
    claim = _claim(db)
    claim.fail("folder_provider_unavailable")
    page = service.page(folder.uid, None, False, 10)
    assert page.health.last_success_at == previous.health.last_success_at
    assert page.groups and not page.health.complete and page.health.retryable
    assert page.health.reason_code == "folder_provider_unavailable"


def test_expiry_cascades_and_scope_reentry_preserves_valid_entries(db: WatchlistsDatabase) -> None:
    """Deleting an occurrence or source must never transfer its exception to a replacement."""
    service, scanner = FolderService(db), FolderScanner(db)
    source = _source(db, "retained")
    entry = UUID(_add(db, source, "History").uid)
    folder = service.save(_draft(Scope(mode="all")), None)
    folder = service.set_exception(folder.uid, entry, "include_entry", 1)
    folder = service.set_exception(folder.uid, UUID(source.uid), "exclude_source", 2)
    assert service.exceptions(folder.uid, limit=1).next_offset == 1
    assert service.exceptions(folder.uid, limit=1, offset=1).next_offset is None
    _add(db, source, "another")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).expire(source.uid, maximum=1, days=0)
    (left,) = service.exceptions(folder.uid).items
    assert left.kind == "exclude_source"
    with pytest.raises(KeyError):
        service.set_exception(folder.uid, entry, "include_entry", 3)
    db.delete_source(source.id)
    assert not service.exceptions(folder.uid).items
    _add(db, _source(db, "retained"), "History")
    assert not _scan(scanner, service.get(folder.uid)).matched


def test_group_and_targeted_corrections(stores: tuple) -> None:
    """Only one copy changes, stale observations expire and incremental totals still cover every group."""
    db, collections, intake, first = stores
    second = UUID(_feed(db, "second").uid)
    entry = intake.register(first, ARTICLE, monitor_uid=None)
    copy = intake.register(second, ARTICLE, monitor_uid=None)
    intake.register(second, dict(ARTICLE, guid="another", url="https://example.org/another"), monitor_uid=None)
    service = FolderService(db, collections)
    folder = _folder(db, automatic=False)
    _finish(db, collections)
    page = service.page(folder.uid, None, False, 10)
    group = next(g for g in page.groups if g.copy_count == 2)
    frozen = FolderSelectionRequest.model_validate(
        _selection(folder.uid, selection="group", group_uid=group.uid, group_version=group.version)
    )
    folder = service.set_exception(folder.uid, first, "exclude_source", 1)
    with pytest.raises(FolderConflict):
        ReadingSync(db, collections).freeze_folder(frozen)
    with pytest.raises(FolderConflict):
        service.copies(folder.uid, group.uid, group.version, None, 5)
    assert service.page(folder.uid, None, False, 10).groups[-1].entry_uids == [copy]
    folder = service.set_exception(folder.uid, first, None, 2)
    targeted = _claim(db)
    assert targeted.request.entry_uids == (entry,)
    assert targeted.batch(collections).processed == 1
    published = targeted.batch(collections)
    assert published.group_count == published.unread_groups == 2
    assert service.page(folder.uid, None, False, 10).groups[-1].copy_count == 2


@pytest.mark.parametrize("kind", ["exclude_source", "exclude_entry", "include_entry"])
def test_provider_checks_current_exceptions(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Skip both forms of inference and guard against stale references, including reused topic inputs."""
    service = FolderService(db)
    feed = _source(db, "private")
    entry = UUID(_add(db, feed, "Restricted").uid)
    other = UUID(_add(db, _source(db, "allowed"), "Allowed").uid)
    draft = _topic(grouping="similar", similarity_threshold=0.7)
    grant = _approval(db, draft)
    folder = service.save(draft, None, grant_uid=grant)
    claim = _claim(db)
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        """Capture only the authorized, mocked destination."""
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(inputs))]})

    _transport(monkeypatch, send)
    target = UUID(feed.uid) if kind == "exclude_source" else entry
    folder = service.set_exception(folder.uid, target, kind, 1)
    assert service.summary(folder.uid).grant_uid == grant
    ref = EmbedEntry(entry, 1, 1)
    for request in (
        EmbedRequest.for_scan(claim.request, [ref], operation="similarity"),
        EmbedRequest.for_scan(claim.request, [], topics=[0], reused=[ref]),
    ):
        with pytest.raises(FolderConflict, match="stale_embedding_inputs"):
            asyncio.run(claim.embeddings().embed(request))
    page = claim.batch()
    assert calls == [[TOPIC["topic"], "Allowed"]]
    results = {r.entry_uid: r for r in page.results}
    assert results[entry].reasons[0].operator == kind
    assert results[entry].truth == (kind == "include_entry")
    assert results[other].truth and claim.publish()
    assert not page.pending
    summary = service.summary(folder.uid)
    live = service.page(folder.uid, None, False, 10)
    assert summary.health.complete and not live.grouping_incomplete
    assert live.manual_exact_groups == summary.manual_exact_groups == int(kind == "include_entry")
    FolderPermissions(db).revoke(grant)
    folder = service.set_exception(folder.uid, target, None, folder.revision)
    assert service.summary(folder.uid).grant_uid is None
    restored = _claim(db)
    assert restored.request.entry_uids == (entry,)
    assert restored.request.grant_uid == grant
    with pytest.raises(FolderConflict, match="folder_permission_required"):
        restored.batch()
    assert calls == [[TOPIC["topic"], "Allowed"]]


def test_manual_exact_heads_do_not_conceal_missing_grouping(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manual inclusion is intentionally exact. Another ungrouped result can still require attention."""
    service = FolderService(db)
    feed = _source(db, "only")
    included = UUID(_add(db, feed, "Different").uid)
    draft = _topic(_rule().model_dump(), grouping="similar", similarity_threshold=0.6)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    folder = service.save(draft, None)
    folder = service.set_exception(folder.uid, included, "include_entry", 1)
    _finish(db)
    preview = service.preview(_edit(folder), None, False).sample
    assert preview.manual_exact_groups == 1 and not preview.grouping_incomplete
    assert service.summary(folder.uid).health.complete
    _add(db, feed, "Physics")
    dispatch_pending(db)
    _finish(db)
    live = service.page(folder.uid, None, False, 10)
    assert live.manual_exact_groups == 1 and live.grouping_incomplete
    assert live.health.reason_code == "grouping_incomplete" and not live.health.complete
    mixed = service.preview(_edit(folder), None, False).sample
    assert mixed.manual_exact_groups == 1 and mixed.grouping_incomplete


def test_manual_inclusion_requires_saved_confirmation(
    stores: tuple, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deliberate manual head receives no vectors or automatic filing, even when collected after save."""
    db, collections, intake, feed = stores
    service = FolderService(db, collections)
    draft = _topic(grouping="similar", similarity_threshold=0.7, file_on_match=True)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    folder = service.save(draft, None)
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    folder = service.set_exception(folder.uid, entry, "include_entry", 1)
    _finish(db, collections)
    assert service.summary(folder.uid).manual_exact_groups == 1
    filing = FilingService(db, collections)
    assert not filing.history(folder.uid)
    service.filing_preview(folder.uid, folder.revision)
    receipt = UUID(_finish(db, collections))
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    assert filing.confirm(folder.uid, receipt).entry_uids == (entry,)
    assert db.get_item(1).is_read and collections.get_content_item(1).is_read


@pytest.mark.parametrize("similar", [True, False])
def test_source_restoration_is_bounded_and_folder_specific(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, similar: bool
) -> None:
    """Coalescing a large source correction leaves another folder's processing and counts alone."""
    service = FolderService(db)
    feed = _source(db, "batch")
    for index in range(101):
        _add(db, feed, f"Article{index}")
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    folder = (
        service.save(_topic(_rule("Article").model_dump(), grouping="similar", similarity_threshold=0.8), None)
        if similar
        else _folder(db, automatic=False)
    )
    other = _folder(db, automatic=False)
    _finish(db)
    _finish(db)
    service.set_exception(folder.uid, UUID(feed.uid), "exclude_source", 1)
    service.set_exception(folder.uid, UUID(feed.uid), None, 2)
    first = _claim(db)
    assert first.request.folder_uid == folder.uid and len(first.request.entry_uids) == 100
    assert first.batch().processed == 100 and first.publish()
    waiting = service.summary(folder.uid)
    assert not waiting.health.complete and waiting.health.state == "pending"
    assert waiting.grouping_incomplete is similar
    assert not waiting.health.reason_code and waiting.operation_uid == first.request.scan_uid
    assert service.summary(other.uid).health.complete and service.summary(other.uid).unread == 101
    assert dispatch_pending(db) == 1
    last = _claim(db)
    assert last.request.folder_uid == folder.uid and len(last.request.entry_uids) == 1
    assert last.batch().processed == 1 and last.publish()
    finished = service.summary(folder.uid)
    assert finished.unread == 101 and finished.health.complete is not similar
    assert finished.health.reason_code == ("grouping_incomplete" if similar else None)


def test_inflight_override_rejects_prepared_evidence(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exclude and remove while the mock responds. The old response can neither stage nor file."""
    service = FolderService(db)
    entry = UUID(_add(db, _source(db, "inflight")).uid)
    draft = _topic()
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    claim = _claim(db)

    async def send(request: httpx.Request) -> httpx.Response:
        service.set_exception(folder.uid, entry, "exclude_entry", 1)
        service.set_exception(folder.uid, entry, None, 2)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(2)]})

    _transport(monkeypatch, send)
    with pytest.raises(FolderConflict, match="stale_embedding_inputs"):
        claim.batch()
    assert not claim.publish()
    assert not FolderScanner(db).members(folder.uid)


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("survivors", [0, 1])
def test_expiry_between_restoration_dispatch_and_claim(
    db: WatchlistsDatabase, retry: bool, survivors: int, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the original target ceiling. Expiry cannot block a sibling or turn an empty retry into a rebuild."""
    service = FolderService(db)
    source = _source(db, "expires")
    _add(db, source, "Physics1")
    kept = UUID(_add(db, source, "Physics2").uid)
    unrelated = UUID(_add(db, _source(db, "unrelated"), "Physics3").uid)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    draft = _draft(Scope(mode="all"))
    if not survivors:
        draft = draft.model_copy(update={"grouping": "similar", "similarity_threshold": 0.7})
    folder = service.save(draft, None)
    _finish(db)
    service.set_exception(folder.uid, UUID(source.uid), "exclude_source", 1)
    service.set_exception(folder.uid, UUID(source.uid), None, 2)
    jobs = FolderJobs(db)
    original = UUID(jobs.latest(folder.uid)["scan_uid"])
    if retry:
        jobs.cancel(original)
    if not survivors:
        _add(db, source, "arrived later")
        monkeypatch.setattr(ScanStore, "regroup", lambda *args, **kwargs: pytest.fail("empty work cannot regroup"))
    with db.transaction() as conn:
        DeliveryRepository(db, conn).expire(source.uid, maximum=1, days=0)
    operation = jobs.retry(original) if retry else jobs.operation(original)
    if operation["state"] != "completed":
        claim = _claim(db)
        assert str(claim.request.scan_uid) == operation["scan_uid"]
        assert claim.batch().processed == survivors
        assert claim.publish()
    assert jobs.operation(UUID(operation["scan_uid"]))["state"] == "completed"
    members = {r.entry_uid for r in FolderScanner(db).members(folder.uid)}
    assert members == ({unrelated, kept} if survivors else {unrelated})


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True])
async def test_worker_rechecks_corrected_page(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, replacement: bool
) -> None:
    """Discard the whole response and ask only about the remaining undecided article under the same lease."""
    service = FolderService(db)
    source = _source(db, "race")
    changed = UUID(_add(db, source, "Corrected").uid)
    other = UUID(_add(db, source, "Unaffected").uid)
    draft = _topic(file_on_match=True)
    if replacement:
        prior = service.save(_draft(Scope(mode="all")), None)
        _finish(db)
        draft = draft.model_copy(update={"uid": prior.uid})
    folder = service.save(draft, 1 if replacement else None, grant_uid=_approval(db, draft))
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        if len(calls) == 1:
            service.set_exception(folder.uid, changed, "include_entry", folder.revision)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(inputs))]})

    _transport(monkeypatch, send)
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda owner: db))
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", staticmethod(lambda owner: CollectionsDatabase.from_backend(owner, db.backend))
    )
    jobs = FolderJobs(db)
    result = await worker.handle_folder_job(_take(jobs.manager, "correction"))
    assert result["state"] == "completed"
    assert calls == [[TOPIC["topic"], "Unaffected", "Corrected"], [TOPIC["topic"], "Unaffected"]]
    active = {r.entry_uid: r for r in FolderScanner(db).members(folder.uid)}
    assert active[changed].reasons[0].operator == "include_entry"
    assert active[other].reasons[0].field == "semantic"
    assert service.summary(folder.uid).health.complete
    assert not db.get_item(1).is_read and not db.get_item(2).is_read


def test_resume_after_inclusion_can_publish_without_revoked_grant(
    stores: tuple, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manual work needs no permission while all remaining semantic work stays pinned to the revoked grant."""
    db, collections, intake, feed = stores
    service = FolderService(db, collections)
    draft = _topic(grouping="similar", similarity_threshold=0.7, file_on_match=True)
    grant = _approval(db, draft)
    folder = service.save(draft, None, grant_uid=grant)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    _finish(db)
    service.pause(folder.uid, "processing", 1)
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    service.set_exception(folder.uid, entry, "include_entry", 2)
    FolderPermissions(db).revoke(grant)
    service.pause(folder.uid, "none", 3)
    resume = _claim(db)
    with monkeypatch.context() as disabled:
        disabled.delenv("WATCHLISTS_SMART_FOLDER_USERS")
        with pytest.raises(FolderConflict, match="folder_permission_required"):
            resume.batch(collections)
    assert resume.batch(collections).matched == 1 and resume.publish(collections)
    summary = service.summary(folder.uid)
    assert summary.health.complete and summary.manual_exact_groups == summary.unread == 1
    assert summary.grant_uid is None and not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    service.set_exception(folder.uid, entry, None, 4)
    pending = _claim(db)
    assert pending.request.grant_uid == grant
    with pytest.raises(FolderConflict, match="folder_permission_required"):
        pending.batch()


def test_revoked_staged_evidence_stays_unpublishable_after_inclusion(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a fresh membership evaluation may publish without permission once every candidate is manual."""
    service = FolderService(db)
    entry = UUID(_add(db, _source(db, "staged")).uid)
    draft = _topic()
    grant = _approval(db, draft)
    folder = service.save(draft, None, grant_uid=grant)
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(2)]})

    _transport(monkeypatch, send)
    claim = _claim(db)
    assert claim.batch().matched == 1
    service.set_exception(folder.uid, entry, "include_entry", 1)
    FolderPermissions(db).revoke(grant)
    with pytest.raises(FolderConflict, match="folder_permission_required"):
        claim.batch()
    assert not claim.publish() and not FolderScanner(db).members(folder.uid)
    claim.fail("folder_permission_required")
    claim.jobs.retry(claim.request.scan_uid)
    _finish(db)
    assert len(calls) == 1
    assert FolderScanner(db).members(folder.uid)[0].reasons[0].operator == "include_entry"


def test_resolved_arrivals_use_only_plain_jobs(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An excluded source cannot schedule remote evaluation for a later entry."""
    service = FolderService(db)
    feed = _source(db, "excluded")
    draft = _topic()
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    _finish(db)
    folder = service.set_exception(folder.uid, UUID(feed.uid), "exclude_source", 1)
    entry = UUID(_add(db, feed).uid)
    dispatch_pending(db)
    job = _claim(db)
    assert not job.request.semantic and job.request.grant_uid is None
    assert job.request.entry_uids == (entry,)
    assert not job.batch().matched and job.publish()
    assert not service.summary(folder.uid).unread


@pytest.mark.parametrize("remove", [True, False])
def test_retry_reclassifies_surviving_targets_without_adopting_permission(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, remove: bool
) -> None:
    """A cancelled manual batch can need inference again but cannot borrow the folder's remote grant."""
    service = FolderService(db)
    source = _source(db, "cancelled")
    draft = _topic()
    grant = _approval(db, draft)
    folder = service.save(draft, None, grant_uid=grant)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    _finish(db)
    service.set_exception(folder.uid, UUID(source.uid), "exclude_source", 1)
    first = UUID(_add(db, source, "One").uid)
    second = UUID(_add(db, source, "Two").uid)
    dispatch_pending(db)
    original = _claim(db)
    assert original.job["job_type"] == "scan" and original.request.grant_uid is None
    original.jobs.cancel(original.request.scan_uid)
    service.set_exception(folder.uid, first, "exclude_entry", 2)
    if remove:
        service.set_exception(folder.uid, UUID(source.uid), None, 3)
        # Reserve the two new operations created by the restoration itself.
        restored = [_claim(db), _claim(db)]
        assert {claim.request.grant_uid for claim in restored} == {None, grant}
    operation = original.jobs.retry(original.request.scan_uid)
    retry = _claim(db)
    assert str(retry.request.scan_uid) == operation["scan_uid"]
    assert set(retry.request.entry_uids) == {first, second}
    assert retry.request.grant_uid is None
    if remove:
        assert retry.job["job_type"] == "semantic" and retry.request.semantic
        with pytest.raises(FolderConflict, match="folder_permission_required"):
            retry.batch()
    else:
        assert retry.job["job_type"] == "scan" and not retry.request.semantic
        assert not retry.batch().matched and retry.publish()


@pytest.mark.parametrize("source", [False, True])
def test_removed_exclusion_does_not_reauthorize_deferred_link(
    stores: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: bool
) -> None:
    """Removing an exception cannot revive a previously interrupted Collections handoff."""
    db, _, _, feed = stores
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "separate.db"))
    intake = delivery.DeliveryService(db, collections)
    service = FolderService(db, collections)
    folder = _folder(db)
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    _scan(scanner, folder)
    sync = ReadingSync(db, collections)
    filing = FilingService(db, collections)
    selection = sync.freeze(SelectionIntent(origin="source", action="read"), [entry])

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(collections, "apply_article_read", unavailable)
        batch = filing.file(selection, folder_uid=folder.uid, preview_uid=None)
        assert batch.pending and db.get_item(1).is_read
    target = feed if source else entry
    service.set_exception(folder.uid, target, "exclude_source" if source else "exclude_entry", 1)
    folder = service.set_exception(folder.uid, target, None, 2)
    _scan(scanner, folder)
    sync.retry_pending(10)
    assert not collections.get_content_item(1).is_read
    assert filing.detail(folder.uid, batch.uid).skipped[batch.pending[0]] == "stale_handoff"


def test_saved_preview_invalidated_through_removal(stores: tuple) -> None:
    """The membership can return to identical IDs while a one-time historical confirmation has expired."""
    db, collections, intake, feed = stores
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    service = FolderService(db, collections)
    folder = _folder(db)
    _finish(db, collections)
    service.filing_preview(folder.uid, 1)
    receipt = UUID(_finish(db, collections))
    service.set_exception(folder.uid, entry, "exclude_entry", 1)
    service.set_exception(folder.uid, entry, None, 2)
    _finish(db, collections)
    with pytest.raises(FolderConflict):
        FilingService(db, collections).confirm(folder.uid, receipt)
    assert not db.get_item(1).is_read


def test_independent_inheritance_at_inclusion_and_pause(stores: tuple) -> None:
    """A manual inclusion inherits Shared state at its new eligibility boundary even if processing is delayed."""
    db, collections, intake, feed = stores
    service = FolderService(db, collections)
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    folder = service.save(_draft(Scope(mode="all")).model_copy(update={"independent": True}), None)
    _finish(db, collections)
    sync = ReadingSync(db, collections)
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="read"), [entry]), True, uuid4())
    folder = service.pause(folder.uid, "processing", 1)
    folder = service.set_exception(folder.uid, entry, "include_entry", 2)
    assert not FolderScanner(db).members(folder.uid)
    assert service.summary(folder.uid).pause == "processing"
    sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="unread"), [entry]), False, uuid4())
    service.pause(folder.uid, "none", 3)
    _finish(db, collections)
    article = service.page(folder.uid, None, False, 10).groups[0].representative
    assert article.local_read and not article.shared_read


def test_include_preserves_published_match_during_pause(stores: tuple) -> None:
    """An inclusion may keep a prior match visible while processing waits. An exclusion removes it now."""
    db, collections, intake, feed = stores
    entry = intake.register(feed, ARTICLE, monitor_uid=None)
    service = FolderService(db, collections)
    folder = _folder(db, automatic=False)
    _finish(db, collections)
    service.pause(folder.uid, "processing", 1)
    service.set_exception(folder.uid, entry, "include_entry", 2)
    assert service.summary(folder.uid).unread == 1
    service.set_exception(folder.uid, entry, "exclude_entry", 3)
    assert service.summary(folder.uid).unread == 0


@given(
    st.booleans(),
    st.lists(st.sampled_from(["include_entry", "exclude_entry", "source", "remove"]), min_size=1, max_size=8),
)
@settings(max_examples=10, deadline=None)
def test_exception_sequences_follow_precedence(
    tmp_path_factory: pytest.TempPathFactory, matches: bool, changes: list[str]
) -> None:
    """Rebuilding after any series of corrections agrees with the editor and never grants filing authority."""
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp("corrections")
        patch.setenv("JOBS_DB_PATH", str(root / "jobs.db"))
        patch.delenv("JOBS_DB_URL", raising=False)
        db = WatchlistsDatabase(124, backend=_store(root / "watch.db"))
        backfill_reader(db, limit=1)
        feed = _source(db, "topic")
        source = UUID(feed.uid)
        entry = UUID(_add(db, feed, "Physics" if matches else "Music").uid)
        service = FolderService(db)
        folder = service.save(_draft(Scope(mode="all")), None)
        blocked, override = False, None
        for step in changes:
            if step == "source":
                blocked = not blocked
                folder = service.set_exception(
                    folder.uid, source, "exclude_source" if blocked else None, folder.revision
                )
            elif step != "remove" or override:
                override = None if step == "remove" else step
                folder = service.set_exception(folder.uid, entry, override, folder.revision)
        expected = not blocked and (override == "include_entry" if override else matches)
        sample = service.preview(_edit(folder), entry, False).sample
        scanner = FolderScanner(db)
        assert _scan(scanner, folder).matched == sample.matched == int(expected)
        assert all(r.is_history for r in scanner.members(folder.uid))
