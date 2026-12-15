"""Item fields, tag links, vocabulary and search commit together on both content stores."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import items, reading
from tldw_Server_API.app.core.DB_Management import schema_once
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = pytest.mark.integration
URL = "https://example.org/article"


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        yield CollectionsDatabase.from_backend("41", backend)
        return
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "content.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield CollectionsDatabase.from_backend("41", backend)
    finally:
        backend.get_pool().close_all()


def save(db, tags, *, url=URL, title="Original", merge=False, media_id=None):
    return db.upsert_content_item(
        origin="reading",
        url=url,
        canonical_url=url,
        domain="example.org",
        title=title,
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
        tags=tags,
        merge_tags=merge,
        media_id=media_id,
    )


def client_for(db):
    app = FastAPI()
    app.include_router(items.router, prefix="/api/v1")
    app.include_router(reading.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=41, username="reader", is_active=True)
    app.dependency_overrides[get_collections_db_for_user] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


def bulk(client, item_ids, action, tags):
    return client.post("/api/v1/items/bulk", json={"item_ids": item_ids, "action": action, "tags": tags})


def search(db, term):
    rows, total = db.list_content_items(q=term)
    assert total == len(rows)  # nosec B101
    return {row.id for row in rows}


def reject_second_link(db):
    """The second distinct link fails after the first row of the replacement was accepted."""
    if db.backend.backend_type == BackendType.SQLITE:
        db.backend.execute("""
            CREATE TRIGGER reject_second_link BEFORE INSERT ON content_item_tags
            WHEN (SELECT name FROM collection_tags WHERE id = NEW.tag_id) = 'rejectme'
             AND (SELECT title FROM content_items WHERE id = NEW.item_id) <> 'Allowed'
            BEGIN SELECT RAISE(ABORT, 'injected link constraint'); END
        """)
    else:
        db.backend.execute("""
            CREATE FUNCTION reject_link() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF (SELECT name FROM collection_tags WHERE id = NEW.tag_id) = 'rejectme'
                    AND (SELECT title FROM content_items WHERE id = NEW.item_id) <> 'Allowed' THEN
                    RAISE EXCEPTION 'injected link constraint' USING ERRCODE = '23514';
                END IF;
                RETURN NEW;
            END $$
        """)
        db.backend.execute("""
            CREATE TRIGGER reject_second_link BEFORE INSERT ON content_item_tags
            FOR EACH ROW EXECUTE FUNCTION reject_link()
        """)


@pytest.mark.parametrize("operation", ["upsert", "create", "reading", "bulk"])
def test_second_link_failure_preserves_fields_links_vocabulary_and_search(store, monkeypatch, operation):
    original = save(store, ["beforetag"])
    reject_second_link(store)
    incoming = ["firsttag", "rejectme"]
    if operation == "bulk":
        with client_for(store) as client:
            response = bulk(client, [original.id], "replace_tags", incoming)
            assert response.status_code == 200, response.text  # nosec B101
            body = response.json()
            assert body["failed"] == 1 and body["succeeded"] == 0  # nosec B101
            assert body["results"] == [{"item_id": original.id, "success": False, "error": "update_failed"}]  # nosec B101
    elif operation == "reading":
        monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: store))
        with client_for(store) as client:
            response = client.patch(
                f"/api/v1/reading/items/{original.id}",
                json={"tags": incoming, "title": "Uncommitted", "favorite": True},
            )
            assert response.status_code == 500, response.text  # nosec B101
            assert response.json() == {"detail": "reading_update_failed"}  # nosec B101
    else:
        url = URL if operation == "upsert" else URL + "/new"
        with pytest.raises(DatabaseError):
            save(store, incoming, url=url, title="Uncommitted")
        if operation == "create":
            assert store.get_content_item_by_url(url) is None  # nosec B101
    stored = store.get_content_item(original.id)
    assert (stored.title, stored.favorite, stored.tags) == ("Original", False, ["beforetag"])  # nosec B101
    assert search(store, "beforetag") == {original.id} and not search(store, "firsttag")  # nosec B101
    assert store.backend.execute("SELECT name FROM collection_tags ORDER BY id").rows == [{"name": "beforetag"}]  # nosec B101


def test_duplicate_empty_and_omitted_tags_preserve_readback_and_search(store):
    original = save(store, ["Seed"])
    result = save(store, ["éclair", "ÉCLAIR", "Seed"], merge=True)
    assert result.tags == ["Seed", "éclair"] and result.id == original.id  # nosec B101
    assert save(store, None, title="Retitled").tags == result.tags  # nosec B101
    assert save(store, [], merge=True).tags == result.tags  # nosec B101
    assert search(store, "éclair") == {original.id}  # nosec B101
    assert store.update_content_item(original.id, tags=[]).tags == []  # nosec B101
    assert search(store, "éclair") == set()  # nosec B101


def test_bulk_result_keeps_successful_siblings_and_hides_other_owners(store):
    blocked = save(store, ["beforetag"])
    allowed = save(store, ["previous"], url=URL + "/allowed", title="Allowed")
    other = CollectionsDatabase.from_backend("52", store.backend)
    private = save(other, ["privatetag"])
    reject_second_link(store)
    with client_for(store) as client:
        response = bulk(
            client, [blocked.id, allowed.id, private.id, allowed.id], "replace_tags", ["firsttag", "rejectme"]
        )
        assert response.status_code == 200, response.text  # nosec B101
        body = response.json()
    assert (body["succeeded"], body["failed"]) == (1, 2)  # nosec B101
    assert [r["error"] for r in body["results"]] == ["update_failed", None, "item_not_found"]  # nosec B101
    assert store.get_content_item(blocked.id).tags == ["beforetag"]  # nosec B101
    assert store.get_content_item(allowed.id).tags == ["firsttag", "rejectme"]  # nosec B101
    assert other.get_content_item(private.id).tags == ["privatetag"]  # nosec B101
    assert search(store, "firsttag") == {allowed.id} and not search(other, "firsttag")  # nosec B101


def test_first_concurrent_saves_resolve_one_item_and_merge_both_tags(store, monkeypatch):
    first_at_insert, resume, entered = Event(), Event(), Event()
    execute = store.backend.execute

    def hold_insert(query, *args, **kwargs):
        if not first_at_insert.is_set() and "insert into content_items " in " ".join(query.lower().split()):
            first_at_insert.set()
            if not resume.wait(6):
                raise TimeoutError("content item insert was never released")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(store.backend, "execute", hold_insert)
    handle = DatabaseBackendFactory.create_backend(store.backend.config)
    other = CollectionsDatabase.from_backend("41", handle)
    finished = Event()

    def second_create():
        entered.set()
        try:
            return save(other, ["cyantag"], merge=True)
        finally:
            finished.set()

    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(save, store, ["ambertag"], merge=True)
            try:
                assert first_at_insert.wait(5)  # nosec B101
                second = workers.submit(second_create)
                assert entered.wait(5)  # nosec B101
                finished.wait(0.5)
            finally:
                resume.set()
            left, right = first.result(), second.result()
        assert left.id == right.id and sorted([left.is_new, right.is_new]) == [False, True]  # nosec B101
        assert store.get_content_item(left.id).tags == ["ambertag", "cyantag"]  # nosec B101
        assert search(store, "ambertag") == search(store, "cyantag") == {left.id}  # nosec B101
    finally:
        handle.get_pool().close_all()


def test_same_request_keeps_first_spelling_in_a_shared_database_fold_slot(store):
    # Some PostgreSQL locales fold the dotted capital I into the ASCII i slot.
    tags = ["İstanbul", "istanbul"]
    same_slot = (
        store.backend.backend_type == BackendType.POSTGRESQL
        and store.backend.execute("SELECT LOWER(?) = LOWER(?) AS same", tuple(tags)).first["same"]
    )
    row = save(store, tags)
    assert set(row.tags) == ({"İstanbul"} if same_slot else set(tags))  # nosec B101


def test_readers_never_see_a_partly_replaced_item(store, monkeypatch):
    item = save(store, ["oldtag"])
    deleted, resume = Event(), Event()
    execute = store.backend.execute

    def hold_deleted(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        if query.lstrip().lower().startswith("delete from content_item_tags"):
            deleted.set()
            if not resume.wait(5):
                raise TimeoutError("blocked tag replacement")
        return result

    monkeypatch.setattr(store.backend, "execute", hold_deleted)
    with ThreadPoolExecutor(max_workers=1) as workers:
        edit = workers.submit(store.update_content_item, item.id, tags=["newtag"], title="Changed")
        try:
            assert deleted.wait(5)  # nosec B101
            before = store.get_content_item(item.id)
            assert (before.title, before.tags) == ("Original", ["oldtag"])  # nosec B101
            assert search(store, "oldtag") == {item.id} and not search(store, "newtag")  # nosec B101
        finally:
            resume.set()
        after = edit.result()
    assert (after.title, after.tags) == ("Changed", ["newtag"])  # nosec B101
    assert search(store, "newtag") == {item.id} and not search(store, "oldtag")  # nosec B101


@pytest.mark.parametrize("lookup", ["item", "media", "url"])
def test_detail_read_keeps_fields_and_tags_from_one_committed_version(store, monkeypatch, lookup):
    item = save(store, ["oldtag"], media_id=9001)
    read_fields, resume = Event(), Event()
    execute = store.backend.execute

    def hold_after_fields(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        normalized = " ".join(query.lower().split())
        if (
            not read_fields.is_set()
            and normalized.startswith("select")
            and "from content_items where" in normalized
            and result.first
        ):
            read_fields.set()
            if not resume.wait(6):
                raise TimeoutError("content item detail never resumed")
        return result

    monkeypatch.setattr(store.backend, "execute", hold_after_fields)
    with client_for(store) as client, ThreadPoolExecutor(max_workers=1) as workers:
        client.app.dependency_overrides[get_media_db_for_user] = lambda: object()
        if lookup == "url":
            pending = workers.submit(store.get_content_item_by_url, URL)
        else:
            identifier = item.id if lookup == "item" else item.media_id
            pending = workers.submit(client.get, f"/api/v1/items/{identifier}")
        try:
            assert read_fields.wait(5)  # nosec B101
            changed = store.update_content_item(item.id, title="Changed", tags=["newtag"])
            assert (changed.title, changed.tags) == ("Changed", ["newtag"])  # nosec B101
        finally:
            resume.set()
        result = pending.result()
    if lookup == "url":
        actual = (result.title, result.tags)
    else:
        assert result.status_code == 200, result.text  # nosec B101
        actual = (result.json()["title"], result.json()["tags"])
    assert actual == ("Original", ["oldtag"])  # nosec B101


def test_opposite_new_vocabulary_on_different_postgres_items_is_safe(pg_restricted_backend):
    db = CollectionsDatabase.from_backend("41", pg_restricted_backend)
    rows = [save(db, [], url=URL + path) for path in ("/left", "/right")]
    first_keys, mutex = [], Lock()
    arriving, inserted = Barrier(2), Barrier(2)

    def edit(item, tags):
        # Each DB handle and psycopg pool belongs to an independent worker.
        backend = type(pg_restricted_backend)(pg_restricted_backend.config)
        try:
            worker = CollectionsDatabase.from_backend("41", backend)
            execute = backend.execute
            first = True

            def coordinated(query, params=None, **kwargs):
                nonlocal first
                if first and "insert into collection_tags " in " ".join(query.lower().split()):
                    first = False
                    with mutex:
                        first_keys.append(params[1])
                    arriving.wait(timeout=5)
                    result = execute(query, params, **kwargs)
                    if first_keys[0] != first_keys[1]:
                        inserted.wait(timeout=5)
                    return result
                return execute(query, params, **kwargs)

            backend.execute = coordinated
            return worker.update_content_item(item.id, tags=tags).tags
        finally:
            backend.get_pool().close_all()

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(edit, rows, (["newamber", "newcyan"], ["newcyan", "newamber"])))
    assert results == [["newamber", "newcyan"], ["newamber", "newcyan"]]  # nosec B101


@pytest.mark.parametrize(
    "first_action, second_action", [("merge", "merge"), ("replace_tags", "add_tags"), ("add_tags", "remove_tags")]
)
def test_independent_writers_serialize_tag_intent_and_search(store, monkeypatch, first_action, second_action):
    item = save(store, ["seedtag"])
    handle = DatabaseBackendFactory.create_backend(store.backend.config)
    second_store = CollectionsDatabase.from_backend("41", handle)
    paused, resume, entered, completed = Event(), Event(), Event(), Event()

    def pause_first(fn):
        def write(sql, *args, **kwargs):
            normalized = " ".join(sql.lower().split())
            if not paused.is_set() and normalized.startswith(
                ("delete from content_item_tags", "insert into content_item_tags")
            ):
                paused.set()
                if not resume.wait(6):
                    raise TimeoutError("tag writer never resumed")
            return fn(sql, *args, **kwargs)

        return write

    monkeypatch.setattr(store.backend, "execute", pause_first(store.backend.execute))
    monkeypatch.setattr(store.backend, "execute_many", pause_first(store.backend.execute_many))

    def edit(db, action, name, second=False):
        if second:
            entered.set()
        try:
            if action == "merge":
                return save(db, [name], merge=True).tags
            with client_for(db) as client:
                result = bulk(client, [item.id], action, [name])
                assert result.status_code == 200 and result.json()["succeeded"] == 1  # nosec B101
        finally:
            if second:
                completed.set()

    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(edit, store, first_action, "ambertag")
            try:
                assert paused.wait(5)  # nosec B101
                name = "seedtag" if second_action == "remove_tags" else "cyantag"
                second = workers.submit(edit, second_store, second_action, name, True)
                assert entered.wait(5)  # nosec B101
                # An unlocked writer finishes here. A serialized writer waits for the first commit.
                completed.wait(0.5)
            finally:
                resume.set()
            first.result()
            second.result()
        expected = {
            "merge": {"seedtag", "ambertag", "cyantag"},
            "replace_tags": {"ambertag", "cyantag"},
            "add_tags": {"ambertag"},
        }[first_action]
        assert set(store.get_content_item(item.id).tags) == expected  # nosec B101
        for name in ("seedtag", "ambertag", "cyantag"):
            assert search(store, name) == ({item.id} if name in expected else set())  # nosec B101
    finally:
        handle.get_pool().close_all()


def test_sqlite_index_write_failure_rolls_back_links_and_item(tmp_path, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "fts.db"))
    )
    try:
        db = CollectionsDatabase.from_backend("41", backend)
        item = save(db, ["oldtag"])
        assert db._fts_available  # nosec B101
        execute = backend.execute

        def fail_index(sql, *args, **kwargs):
            if "insert into content_items_fts(rowid" in sql.lower():
                raise DatabaseError("injected FTS write failure")
            return execute(sql, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(backend, "execute", fail_index)
            with pytest.raises(DatabaseError):
                db.update_content_item(item.id, title="Uncommitted", tags=["newtag"])
        stored = db.get_content_item(item.id)
        assert (stored.title, stored.tags) == ("Original", ["oldtag"])  # nosec B101
        assert search(db, "oldtag") == {item.id} and not search(db, "newtag")  # nosec B101
    finally:
        backend.get_pool().close_all()


@pytest.mark.parametrize("ddl", ["content=''", "contentless_delete=1, content=''", None])
def test_warm_adapters_honor_actual_sqlite_search_capabilities(tmp_path, ddl):
    if ddl and "contentless_delete" in ddl and sqlite3.sqlite_version_info < (3, 43):
        pytest.skip("SQLite before 3.43 lacks the optional contentless_delete table format")
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "warm.db"))
    )
    try:
        # Establish the memo on the existing file, then supply a deployed table variant.
        backend.execute("SELECT 1")
        CollectionsDatabase.from_backend("41", backend)
        backend.execute("DROP TABLE content_items_fts")
        if ddl is not None:
            backend.execute(f"CREATE VIRTUAL TABLE content_items_fts USING fts5(title, summary, metadata, {ddl})")
        warm = CollectionsDatabase.from_backend("41", backend)
        item = save(warm, ["oldtag"])
        again = CollectionsDatabase.from_backend("41", backend)
        assert again.update_content_item(item.id, tags=["newtag"]).tags == ["newtag"]  # nosec B101
        assert search(again, "newtag") == {item.id} and not search(again, "oldtag")  # nosec B101
        assert bool(again._fts_available) == (ddl is not None)  # nosec B101
    finally:
        backend.get_pool().close_all()


def test_legacy_stale_and_missing_index_rows_are_repaired_once_with_retry(tmp_path, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "legacy.db"))
    )
    try:
        db = CollectionsDatabase.from_backend("41", backend)
        stale = save(db, ["ghosttag"])
        missing = save(db, ["missingtag"], url=URL + "/missing")
        # Reproduce a pre-fix file where data committed independently of FTS.
        backend.execute("DROP TABLE IF EXISTS collections_fts_migrations")
        [actual] = db.ensure_collection_tag_ids(["actualtag"])
        backend.execute("UPDATE content_item_tags SET tag_id = ? WHERE item_id = ?", (actual, stale.id))
        backend.execute(
            "INSERT INTO content_items_fts(content_items_fts, rowid, title, summary, metadata) "
            "VALUES ('delete', ?, 'Original', '', 'missingtag')",
            (missing.id,),
        )
        assert search(db, "ghosttag") == {stale.id} and not search(db, "missingtag")  # nosec B101
        original = backend.execute
        rebuilds = []
        interrupted = True

        def observe(query, *args, **kwargs):
            if "VALUES('delete-all')" in query:
                rebuilds.append(True)
            if interrupted and "INSERT INTO content_items_fts(rowid" in query:
                raise DatabaseError("interrupted legacy index rebuild")
            return original(query, *args, **kwargs)

        monkeypatch.setattr(backend, "execute", observe)
        with pytest.raises(DatabaseError):
            CollectionsDatabase.from_backend("41", backend)
        assert search(db, "ghosttag") == {stale.id}  # nosec B101
        interrupted = False
        repaired = CollectionsDatabase.from_backend("41", backend)
        assert not search(repaired, "ghosttag") and search(repaired, "actualtag") == {stale.id}  # nosec B101
        assert search(repaired, "missingtag") == {missing.id}  # nosec B101
        schema_once.reset("collections")  # a new process must observe the durable repair receipt
        reopened = CollectionsDatabase.from_backend("41", backend)
        assert reopened.update_content_item(stale.id, tags=["later"]).tags == ["later"]  # nosec B101
        assert search(reopened, "later") == {stale.id} and not search(reopened, "actualtag")  # nosec B101
        assert len(rebuilds) == 2  # one interruption and one successful repair  # nosec B101
    finally:
        backend.get_pool().close_all()
