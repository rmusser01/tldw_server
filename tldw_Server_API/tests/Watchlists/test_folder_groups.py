"""Observed pages and one-hop actions on matching occurrences."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, ScanRequest, Scope
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest, ReadCommand
from tldw_Server_API.app.core.DB_Management import smart_folders
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import _backfill_groups
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import delivery, folder_scan
from tldw_Server_API.app.core.Watchlists.delivery import article_key
from tldw_Server_API.app.core.Watchlists.folder_groups import Entry, group_entries, group_key
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.tests.DB_Management._folder_rehearsal import plans
from tldw_Server_API.tests.Watchlists.test_folder_api import (
    BASE,
    FOLDERS,
    _command,
    _publish,
    _selection,
)
from tldw_Server_API.tests.Watchlists.test_folder_api import (
    clients as clients,
)
from tldw_Server_API.tests.Watchlists.test_folder_api import (
    db as db,
)
from tldw_Server_API.tests.Watchlists.test_folder_scan import _add, _request
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft, _rule
from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source
from tldw_Server_API.tests.Watchlists.test_reader_sync import three_copies


@pytest.mark.unit
@pytest.mark.parametrize("host", ["host|other", "%xx", "[::1]suffix", "-bad.example", "a..b", "999.1.2.3"])
def test_malformed_authorities_cannot_identify_exact_copies(host: str) -> None:
    """Even a deliverable reg-name can be unsuitable as proof of an exact match."""
    uid = uuid4()
    assert group_key(uuid4(), uid, f"https://{host}/story", "exact") == uid


@pytest.mark.integration
@pytest.mark.parametrize("url", ["http://rss_service/story", "https://%65xample.org/story"])
def test_registered_names_are_singletons_after_delivery(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """Both deliveries remain visible without granting a group read to the other source."""
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    registry = delivery.DeliveryService(db, collections)
    ids = [registry.register(UUID(_feed(db, name).uid), dict(ARTICLE, url=url), monitor_uid=None) for name in "AB"]
    assert all(ids)
    service = FolderService(db, collections)
    draft = FolderDraft(name="Articles", scope=Scope(mode="all"), rule=_rule("article"))
    assert service.preview(draft, None, False).sample.group_count == 2
    uid = service.save(draft, None).uid
    _publish(db, uid)
    groups = service.page(uid, None, False, 10).groups
    assert [group.entry_uids for group in groups] == [[ids[1]], [ids[0]]]
    request = _selection(uid, selection="group", group_uid=groups[0].uid, group_version=groups[0].version)
    frozen = ReadingSync(db, collections).freeze_folder(FolderSelectionRequest.model_validate(request))
    assert frozen.target_uids == (ids[1],)


@pytest.mark.integration
@pytest.mark.parametrize("url", ["https://host|other/story", "https://%xx/story"])
def test_malformed_authorities_stay_separate_on_preview_and_read(db: WatchlistsDatabase, url: str) -> None:
    """Identical invalid URLs each retain their own entry and decision."""
    entries = [
        db.record_scraped_item(
            source_id=_source(db, name).id,
            run_id=None,
            job_id=None,
            media_id=None,
            media_uuid=None,
            url=url,
            title="Physics",
            summary=None,
            published_at=None,
            tags=[],
            status="ingested",
        )
        for name in "AB"
    ]
    draft = _draft(Scope(mode="all"))
    service = FolderService(db)
    sample = service.preview(draft, None, False).sample
    assert sample.group_count == sample.unread_groups == 2
    folder = service.save(draft, None)
    _publish(db, folder.uid)
    page = service.page(folder.uid, None, False, 10)
    assert page.unread == 2 and all(group.copy_count == 1 for group in page.groups)
    group = page.groups[0]
    sync = ReadingSync(db, CollectionsDatabase.from_backend(db.user_id, db.backend))
    request = _selection(folder.uid, selection="group", group_uid=group.uid, group_version=group.version)
    frozen = sync.freeze_folder(FolderSelectionRequest.model_validate(request))
    assert frozen.target_uids == (UUID(entries[1].uid),)
    sync.apply(
        ReadCommand(folder_uid=folder.uid, operation_id=uuid4(), selection_id=frozen.selection_id, action="read")
    )
    assert not db.get_item(entries[0].id).is_read
    assert service.summary(folder.uid).unread == 1


@pytest.mark.integration
@pytest.mark.parametrize("unified", [True, False])
def test_folder_confirmation_counts_distinct_groups_entries_and_links(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], monkeypatch: pytest.MonkeyPatch, unified: bool
) -> None:
    """The frozen count describes the selected folder articles even with no Collections write."""
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    _, _, ids, _ = three_copies(db, collections, monkeypatch)
    _add(db, _source(db, "D"), "Article-four")
    service = FolderService(db)
    folder = service.save(FolderDraft(name="Articles", scope=Scope(mode="all"), rule=_rule("article")), None)
    _publish(db, folder.uid)
    sync = ReadingSync(db, collections)
    if not unified:
        sync.set_preference("watchlists_only", sync.preference().version)
    frozen = sync.freeze_folder(FolderSelectionRequest.model_validate(_selection(folder.uid)))
    assert frozen.group_count == 2
    preview = sync.preview(frozen)
    assert (preview.group_count, preview.entry_count, preview.article_count) == (2, 4, int(unified))
    request = _selection(folder.uid, selection="entry", ids=[str(item) for item in ids[:2]])
    selection = clients[0].post(BASE + "/read-selections", json=request).json()
    assert (selection["group_count"], selection["entry_count"], selection["article_count"]) == (1, 2, int(unified))


@pytest.mark.unit
def test_upgrade_rekeys_previously_merged_malformed_authorities(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repair the old identity in place without waiting for another edit or delivery."""
    for name in "AB":
        db.record_scraped_item(
            source_id=_source(db, name).id,
            run_id=None,
            job_id=None,
            media_id=None,
            media_uuid=None,
            url="https://host|other/story",
            title="Physics",
            summary=None,
            published_at=None,
            tags=[],
            status="ingested",
        )
    service = FolderService(db)
    uid = service.save(_draft(Scope(mode="all")), None).uid
    key = str(uuid4())
    with monkeypatch.context() as prior:
        prior.setattr(folder_scan, "match_identity", lambda *args, **kwargs: (key, 0))
        _publish(db, uid)
    assert service.summary(uid).unread == 1
    original = smart_folders._begin_upgrade

    def version_one(backend: Any, conn: Any, component: str, target: int = 1) -> int | None:
        """Simulate an existing schema with keys issued under the older URL check."""
        if component == "folder_groups" and target == 2:
            return 1
        return original(backend, conn, component, target)

    monkeypatch.setattr(smart_folders, "_begin_upgrade", version_one)
    with db.transaction() as conn:
        smart_folders.install_scans(db.backend, conn)
    assert service.summary(uid).unread == 2


@pytest.mark.integration
def test_exact_group_uses_the_original_visible_copies(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """A+B change once, C stays unread and a late fourth delivery reopens only the group."""
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    service = delivery.DeliveryService(db, collections)
    feeds = [_feed(db, name) for name in "ABCD"]
    a, b, c = [
        service.register(
            UUID(feed.uid), {**ARTICLE, "url": ARTICLE["url"] + "?utm_source=" + feed.name}, monitor_uid=None
        )
        for feed in feeds[:3]
    ]
    scope = Scope(source_uids=[feed.uid for feed in feeds if feed.name != "C"])
    folders = FolderService(db, collections)
    folder = folders.save(FolderDraft(name="Articles", scope=scope, rule=_rule("article")), None)
    uid = folder.uid
    _publish(db, uid)
    groups = folders.page(uid, None, False, 1).groups
    assert len(groups) == 1
    group = groups[0]
    assert group.unread is True
    assert group.entry_uids == [b, a]
    assert folders.list().folders[0].unread == 1
    assert article_key("https://example.org/?ref=A") != article_key("https://example.org/?ref=B")
    assert article_key("https://example.org/#/a") != article_key("https://example.org/#/b")
    sync = ReadingSync(db, collections)
    request = _selection(uid, selection="group", group_uid=group.uid, group_version=group.version)
    snapshot = sync.freeze_folder(FolderSelectionRequest.model_validate(request))
    assert len(snapshot.articles) == 1
    command = ReadCommand(folder_uid=uid, operation_id=uuid4(), selection_id=snapshot.selection_id, action="read")
    sync.apply(command)
    items = [db.get_item(idx) for idx in range(1, 4)]
    updated = {UUID(item.uid) for item in items if item.is_read}
    assert updated == {a, b}
    assert c not in updated
    assert not any(item.reviewed for item in items)
    assert folders.summary(uid).unread == 0
    assert not folders.page(uid, None, True, 10).groups
    article = collections.list_content_items()[0][0]
    assert article.read_version == 1
    late = service.register(UUID(feeds[3].uid), ARTICLE, monitor_uid=None)
    scanner = FolderScanner(db, collections)
    scan = _request(folder, "incremental", db.get_item(4))
    scanner.scan(scan, None, 1)
    assert scanner.publish(scan.scan_uid)
    reopened = folders.page(uid, None, True, 1)
    assert reopened.unread == 1 and reopened.next_cursor is None
    assert reopened.groups[0].entry_uids == [late, b, a]
    assert reopened.groups[0].version != group.version
    assert collections.get_content_item(article.id).read_version == 1


@pytest.mark.integration
def test_page_counts_and_expansion_precede_filtering(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]
) -> None:
    """The representative may already be read. The full group still belongs to an unread page."""
    http, other = clients
    a, b, c = [_source(db, name) for name in "ABC"]
    first = _add(db, a)
    _add(db, a, "Physics-news")
    second = _add(db, b)
    latest = _add(db, c)
    folders = FolderService(db)
    folder = folders.save(_draft(Scope(mode="all")), None)
    uid = folder.uid
    _publish(db, uid)
    select = BASE + "/read-selections"
    actions = BASE + "/read-actions"
    entry = _selection(uid, selection="entry", ids=[latest.uid], action="read_and_review")
    frozen = http.post(select, json=entry).json()
    assert http.post(actions, json=_command(uid, frozen, "read_and_review")).status_code == 200
    path = f"{FOLDERS}/{uid}"
    page = http.get(path + "/items?limit=1&unread_only=true").json()
    group = page["groups"][0]
    assert page["unread"] == 2 and group["copy_count"] == 3
    assert group["representative"]["reviewed"] and group["unread"]
    assert not any(db.get_item(i.id).reviewed for i in [first, second])
    following = http.get(path + "/items?unread_only=true&cursor=" + page["next_cursor"]).json()
    assert following["groups"][0]["representative"]["title"] == "Physics-news"
    expand = path + "/groups/" + group["uid"] + "/copies?limit=1&version=" + group["version"]
    assert other.get(expand).status_code == 404
    one = http.get(expand).json()
    two = http.get(expand + "&cursor=" + one["next_cursor"]).json()
    three = http.get(expand + "&cursor=" + two["next_cursor"]).json()
    assert [p["copies"][0]["uid"] for p in (one, two, three)] == [latest.uid, second.uid, first.uid]
    assert three["next_cursor"] is None and three["representative"] == group["representative"]
    assert all(p["uid"] == group["uid"] and p["version"] == group["version"] for p in (one, two, three))
    assert (
        http.post(select, json=_selection(uid, selection="page", page_token=page["page_token"])).json()["entry_count"]
        == 3
    )
    assert http.post(select, json=_selection(uid, selection="filtered", unread_only=True)).json()["entry_count"] == 4
    group_request = _selection(uid, selection="group", group_uid=group["uid"], group_version=group["version"])
    for action in ("read_and_review", "review", "unreview"):
        assert http.post(select, json={**group_request, "action": action}).status_code == 422
    assert http.post(select, json=_selection(uid, selection="page", page_token=one["next_cursor"])).status_code == 409
    pending = http.post(select, json=group_request).json()
    _add(db, _source(db, "D"))
    _publish(db, uid)
    assert http.get(expand + "&cursor=" + one["next_cursor"]).status_code == 409
    assert http.post(select, json=group_request).status_code == 409
    assert http.post(actions, json=_command(uid, pending)).status_code == 409
    refreshed = http.get(path + "/items").json()["groups"][0]
    assert refreshed["copy_count"] == 4
    pending = http.post(select, json={**group_request, "group_version": refreshed["version"]}).json()
    db.update_item_flags(first.id, status="ignored")
    assert http.post(actions, json=_command(uid, pending)).status_code == 409
    assert http.get(path + "/items").json()["groups"][0]["copy_count"] == 3
    assert not db.get_item(second.id).is_read


@pytest.mark.unit
def test_exact_reader_seeks_to_the_folder_and_page_boundary(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLite should skip other folders and previous pages on a single-folder request."""
    source = _source(db, "coverage")
    for title in ("Physics A", "Physics B", "Physics C"):
        _add(db, source, title)
    service = FolderService(db)
    uid = service.save(_draft(Scope(mode="all")), None).uid
    _publish(db, uid)
    reader = smart_folders.FolderReader(db, None)
    _, second, third = reader.heads(uid, similar=False, limit=3)
    boundary = (second["newest"], second["group_uid"])
    statements: list[tuple[str, Any]] = []
    execute = reader.execute

    def capture(query: str, params: Any) -> Any:
        statements.append((query, params))
        return execute(query, params)

    monkeypatch.setattr(reader, "execute", capture)
    assert reader.summary(uid)["unread"] == 3
    plan = plans(db, statements)
    head_reads = [line for line in plan.splitlines() if "SEARCH h USING" in line and "head" in line]
    assert head_reads and all("bucket=?" in line for line in head_reads), plan
    statements.clear()
    assert reader.heads(uid, similar=False, before=boundary, limit=1) == [third]
    plan = plans(db, statements)
    assert "bucket=? AND newest<?" in plan, plan


@pytest.mark.unit
@pytest.mark.parametrize(("mode", "expected"), [("exact", 1), ("separate", 2)])
def test_preview_across_batches_matches_published_groups(db: WatchlistsDatabase, mode: str, expected: int) -> None:
    """Base the diff on every staged batch, including copies on earlier pages."""
    feeds = [_source(db, name) for name in "AB"]
    for feed in feeds:
        _add(db, feed)
    draft = _draft(Scope(mode="all")).model_copy(update={"grouping": mode})
    scanner = FolderScanner(db)
    preview = ScanRequest(mode="preview", draft=draft)
    first = scanner.scan(preview, None, 1)
    complete = scanner.scan(preview, first.next_cursor, 1)
    assert complete.matched == 2 and complete.group_count == complete.unread_groups == expected
    folders = FolderService(db)
    folder = folders.save(draft, None)
    _publish(db, folder.uid)
    assert folders.summary(folder.uid).unread == expected
    assert len(folders.page(folder.uid, None, False, 10).groups) == expected
    _add(db, feeds[0])
    _publish(db, folder.uid)
    assert folders.summary(folder.uid).unread == 3
    assert all(g.copy_count == 1 for g in folders.page(folder.uid, None, False, 10).groups)


@pytest.mark.integration
def test_unseen_copy_invalidates_the_whole_observation(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]
) -> None:
    """Versions and page targets include copies beyond the first bounded slice."""
    entries = [_add(db, _source(db, name)) for name in "ABCDEFGH"]
    service = FolderService(db)
    folder = service.save(_draft(Scope(mode="all")), None)
    _publish(db, folder.uid)
    page = service.page(folder.uid, None, False, 1)
    [group] = page.groups
    assert group.copy_count == 8 and 0 < len(group.copies) < 8
    more = service.copies(folder.uid, group.uid, group.version, group.next_cursor, 50)
    assert more.next_cursor is None
    assert group.entry_uids + more.entry_uids == [UUID(item.uid) for item in reversed(entries)]
    http, _ = clients
    request = _selection(folder.uid, selection="page", page_token=str(page.page_token))
    snapshot = http.post(BASE + "/read-selections", json=request).json()
    assert snapshot["entry_count"] == 8
    db.update_item_flags(entries[0].id, reviewed=True)
    assert http.post(BASE + "/read-selections", json=request).status_code == 409
    assert http.post(BASE + "/read-actions", json=_command(folder.uid, snapshot)).status_code == 409
    assert service.summary(folder.uid).unread == 1
    after = service.page(folder.uid, None, False, 1).groups[0]
    assert after.uid == group.uid and after.version != group.version


@pytest.mark.unit
def test_legacy_matches_backfill_from_their_own_definitions(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two old projections and an unsaved draft must retain their own grouping modes on upgrade."""
    for feed in "AB":
        _add(db, _source(db, feed))
    service = FolderService(db)
    draft = _draft(Scope(mode="all"))
    exact = service.save(draft, None)
    separate = service.save(draft.model_copy(update={"name": "Separate", "grouping": "separate"}), None)
    scanner = FolderScanner(db)
    preview = ScanRequest(mode="preview", draft=draft)
    # Reproduce pre-upgrade matches with no persisted key.
    with monkeypatch.context() as old:
        old.setattr(folder_scan, "match_identity", lambda *args, **kwargs: (None, 0))
        _publish(db, exact.uid)
        _publish(db, separate.uid)
        assert scanner.scan(preview, None, 2).group_count == 2
    assert service.summary(exact.uid).unread == 2
    with db.transaction() as conn:
        _backfill_groups(db.backend, conn)
        _backfill_groups(db.backend, conn)
    assert service.summary(exact.uid).unread == 1
    assert service.summary(separate.uid).unread == 2
    assert scanner.progress(preview.scan_uid).group_count == 1
    assert all(not db.get_item(i).is_read for i in (1, 2))


@pytest.mark.unit
def test_ambiguous_and_reused_urls_stay_separate() -> None:
    """Neither conflicting links, unresolved provenance nor two GUIDs on a reused URL permit grouping."""
    a = Entry(uuid4(), ARTICLE["url"], 1, False, source_uid=uuid4(), article_uid=uuid4())
    for b in [
        Entry(uuid4(), a.url, 2, False, source_uid=a.source_uid),
        Entry(uuid4(), a.url, 2, False, article_uid=uuid4()),
        Entry(uuid4(), a.url, 2, False, ambiguous=True),
    ]:
        assert len(group_entries([a, b], "exact")) == 2


@pytest.mark.unit
@given(st.permutations(range(4)))
def test_exact_group_order_is_independent_of_batch_order(order: list[int]) -> None:
    """Preserve anonymous URLs as singletons and derive a stable mixed group."""
    urls = [None, "bad", "https://A:443/p;v?utm_source=a", "https://a/p;v"]
    entries = [Entry(UUID(int=i + 1), urls[i], i, i == 3) for i in order]
    groups = group_entries(entries, "exact")
    assert [g.copy_count for g in groups] == [2, 1, 1]
    assert groups[0].unread and groups[0].entry_uids == [UUID(int=4), UUID(int=3)]
    assert groups == group_entries(list(reversed(entries)), "exact")
    assert len(group_entries(entries, "separate")) == len(entries)
