"""World-book batches use one owner-scoped transaction on both supported stores."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as endpoint
from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDB,
    ConflictError,
    InputError,
)

pytestmark = pytest.mark.integration
ROOT = "/api/v1/characters/world-books"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def handles(request, tmp_path):
    backend = None
    opened = []
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))

    def open_service(owner="180"):
        db = CharactersRAGDB(tmp_path / f"owner-{owner}.db", client_id=owner, backend=backend)
        opened.append(db)
        return WorldBookService(db)

    try:
        yield open_service
    finally:
        for db in opened:
            db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def api(handles):
    service = handles()
    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1/characters")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: service.db
    with TestClient(app, raise_server_exceptions=False) as client:
        yield service, client


def entry(content="lore", **kwargs):
    return {"keywords": [content], "content": content, **kwargs}


def install_failure(db):
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute(
                "CREATE FUNCTION reject_lore_row() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN RAISE EXCEPTION 'reject test row'; END $$"
            )
            conn.execute(
                "CREATE TRIGGER reject_lore BEFORE INSERT ON world_book_entries FOR EACH ROW "
                "WHEN (NEW.content='third') EXECUTE FUNCTION reject_lore_row()"
            )
        else:
            conn.execute(
                "CREATE TRIGGER reject_lore BEFORE INSERT ON world_book_entries WHEN NEW.content='third' "
                "BEGIN SELECT RAISE(ABORT, 'reject test row'); END"
            )


def drop_failure(db):
    with db.transaction() as conn:
        conn.execute(
            "DROP TRIGGER reject_lore ON world_book_entries"
            if db.backend_type == BackendType.POSTGRESQL
            else "DROP TRIGGER reject_lore"
        )


def contents(service, book):
    return sorted(row["content"] for row in service.get_entries(book))


@pytest.mark.parametrize("op", ["import", "merge", "clone", "add"])
@pytest.mark.parametrize("caller_owned", [False, True])
def test_third_insert_failure_rolls_back_only_the_batch_and_allows_retry(handles, op, caller_owned):
    service = handles()
    rows = [entry("first", priority=3), entry("second", priority=2), entry("third", priority=1)]
    existing = None
    if op in ("merge", "add"):
        existing = service.create_world_book("dest")
        service.add_entry(existing, ["kept"], "kept")
    if op == "clone":
        source = service.create_world_book("source")
        service.bulk_add_entries(source, rows)

    def apply():
        if op == "add":
            service.bulk_add_entries(existing, rows)
            return existing
        if op == "clone":
            return service.clone_world_book(source, "dest")
        return service.import_world_book({"name": "dest", "entries": rows}, merge_on_conflict=op == "merge")

    install_failure(service.db)

    def failed_batch():
        with pytest.raises((sqlite3.IntegrityError, BackendError), match="reject test row|PostgreSQL"):
            apply()

    if caller_owned:
        with service.db.transaction():
            service.create_world_book("before")
            failed_batch()
            service.create_world_book("after")
        assert service.get_world_book(name="before") and service.get_world_book(name="after")  # nosec B101
    else:
        failed_batch()
    visible = handles()
    if existing:
        assert contents(visible, existing) == ["kept"]  # nosec B101
    else:
        assert visible.get_world_book(name="dest") is None  # nosec B101
    drop_failure(service.db)
    result = apply()
    expected = ["first", "second", "third"] + (["kept"] if existing else [])
    assert contents(handles(), result) == sorted(expected)  # nosec B101


def test_mounted_import_reports_actual_create_merge_and_preserves_entry_flags(api):
    service, client = api
    row = entry(
        "Hero",
        enabled="false",
        priority=150,
        case_sensitive="true",
        regex_match="false",
        whole_word_match="false",
        group=" Lore ",
        appendable="true",
        metadata={"custom": 4, "recursive_scanning": True},
    )
    make = {
        "world_book": {"name": " Campaign ", "recursive_scanning": "true"},
        "entries": [row],
        "merge_on_conflict": True,
    }
    created = client.post(f"{ROOT}/import", json=make)
    assert created.status_code == 201, created.text  # nosec B101
    first = created.json()
    assert (first["name"], first["entries_imported"], first["merged"]) == ("Campaign", 1, False)  # nosec B101
    assert WorldBookService(service.db).get_world_book(first["world_book_id"])["version"] == 1  # nosec B101
    second = client.post(f"{ROOT}/import", json={**make, "entries": [entry("Extra")]})
    assert second.status_code == 201, second.text  # nosec B101
    assert (second.json()["world_book_id"], second.json()["merged"]) == (first["world_book_id"], True)  # nosec B101
    book = service.get_world_book(first["world_book_id"])
    assert book["version"] == 2  # nosec B101
    hero = next(r for r in service.get_entries(book["id"]) if r["content"] == "Hero")
    assert (hero["priority"], hero["enabled"], hero["case_sensitive"], hero["whole_word_match"]) == (
        100,
        False,
        True,
        False,
    )  # nosec B101
    assert (hero["group"], hero["appendable"], hero["recursive_scanning"], hero["metadata"]["custom"]) == (
        "Lore",
        True,
        True,
        4,
    )  # nosec B101
    rejected = client.post(f"{ROOT}/import", json={**make, "merge_on_conflict": False})
    assert rejected.status_code == 409  # nosec B101
    invalid = client.post(
        f"{ROOT}/import",
        json={"world_book": {"name": "broken"}, "entries": [entry("one"), entry("two"), {"content": "missing"}]},
    )
    assert 400 <= invalid.status_code < 500, invalid.text  # nosec B101
    assert service.get_world_book(name="broken") is None  # nosec B101


@pytest.mark.parametrize("operation", ["enable", "disable", "set_priority", "delete"])
def test_mounted_bulk_counts_distinct_visible_ids_and_keeps_input_failure_order(api, handles, operation):
    service, client = api
    own = service.create_world_book("one")
    other = service.create_world_book("other live book")
    gone = service.create_world_book("deleted book")
    first = service.add_entry(own, ["first"], "one", enabled=False)
    second = service.add_entry(other, ["second"], "two", enabled=False)
    hidden = service.add_entry(gone, ["hidden"], "three")
    service.delete_world_book(gone)
    foreign = handles("181")
    other_book = foreign.create_world_book("other owner")
    if service.db.backend_type == BackendType.POSTGRESQL:
        missing = foreign.add_entry(other_book, ["foreign"], "foreign")
    else:
        missing = 100001
    ids = [second, missing, first, hidden, first, missing, second, hidden]
    response = client.post(f"{ROOT}/entries/bulk", json={"operation": operation, "entry_ids": ids, "priority": 140})
    assert response.status_code == 200, response.text  # nosec B101
    data = response.json()
    assert (data["affected_count"], data["failed_ids"], data["success"]) == (2, [missing, hidden], False)  # nosec B101
    for idx in (first, second):
        record = service.get_entry(idx)
        if operation == "delete":
            assert record is None  # nosec B101
        elif operation == "set_priority":
            assert record["priority"] == 100  # nosec B101
        else:
            assert record["enabled"] is (operation == "enable")  # nosec B101
    if service.db.backend_type == BackendType.POSTGRESQL:
        assert foreign.get_entry(missing)["content"] == "foreign"  # nosec B101


def test_missing_priority_is_rejected_before_database_acquisition(api):
    _, client = api
    acquisitions = []

    def acquire():
        acquisitions.append(True)
        raise AssertionError("invalid operation acquired the database")

    client.app.dependency_overrides[get_chacha_db_for_user] = acquire
    response = client.post(f"{ROOT}/entries/bulk", json={"operation": "set_priority", "entry_ids": [123]})
    assert response.status_code == 422, response.text  # nosec B101
    assert not acquisitions  # nosec B101


def test_valid_large_batches_use_bounded_writes_and_one_commit(api, monkeypatch):
    service, client = api
    db = service.db
    original = db.transaction
    commits = []
    statements = []
    depth = 0

    class Traced:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, *params):
            statements.append((sql.split()[0].upper(), len(params[0]) if params else 0))
            return self.conn.execute(sql, *params)

        def __getattr__(self, name):
            return getattr(self.conn, name)

    @contextmanager
    def track(*args, **kwargs):
        nonlocal depth
        outer = depth == 0
        depth += 1
        try:
            with original(*args, **kwargs) as conn:
                yield Traced(conn)
            if outer:
                commits.append(True)
        finally:
            depth -= 1

    monkeypatch.setattr(db, "transaction", track)
    monkeypatch.setattr(WorldBookService, "_init_tables", lambda _self: None)
    rows = [entry(f"row-{i}") for i in range(405)]
    result = client.post(f"{ROOT}/import", json={"world_book": {"name": "many"}, "entries": rows})
    assert result.status_code == 201, result.text  # nosec B101
    assert len(commits) == 1  # nosec B101
    ids = [r["id"] for r in service.get_entries(result.json()["world_book_id"])]
    commits.clear()
    statements.clear()
    result = client.post(f"{ROOT}/entries/bulk", json={"operation": "disable", "entry_ids": ids})
    assert result.status_code == 200 and result.json()["affected_count"] == len(rows)  # nosec B101
    writes = [size for operation, size in statements if operation == "UPDATE"]
    assert 1 <= len(writes) <= 5 and max(writes) < 405  # nosec B101
    assert len(commits) == 1  # nosec B101


@pytest.mark.parametrize("allow_merge", [False, True])
def test_simultaneous_imports_observe_one_real_creation(handles, allow_merge):
    services = [handles(), handles()]
    start = Barrier(2)

    def run_import(index):
        service = services[index]
        start.wait(timeout=10)
        try:
            return service.import_world_book_with_outcome(
                {"world_book": {"name": "simultaneous"}, "entries": [entry(f"source-{index}")]},
                merge_on_conflict=allow_merge,
            )
        except ConflictError:
            return None
        finally:
            service.db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run_import, [0, 1]))
    created = [value for value in results if value is not None]
    assert sorted(item["merged"] for item in created) == ([False, True] if allow_merge else [False])  # nosec B101
    assert len({item["world_book_id"] for item in created}) == 1  # nosec B101
    expected = [f"source-{index}" for index, result in enumerate(results) if result is not None]
    assert contents(handles(), created[0]["world_book_id"]) == expected  # nosec B101


@pytest.mark.parametrize("op", ["new", "merge", "add", "clone"])
def test_late_invalid_keywords_leave_destination_untouched(handles, op):
    service = handles()
    rows = [entry("one", priority=3), entry("two", priority=2), entry("invalid", priority=1)]
    rows[-1]["keywords"] = []
    existing = None
    if op in ("merge", "add"):
        existing = service.create_world_book("destination")
        service.add_entry(existing, ["original"], "original")
    if op == "clone":
        source = service.create_world_book("legacy source")
        service.bulk_add_entries(
            source, [entry("one", priority=3), entry("two", priority=2), entry("invalid", priority=1)]
        )
        with service.db.transaction() as conn:
            conn.execute(
                "UPDATE world_book_entries SET keywords = '[]' WHERE world_book_id = ? AND content='invalid'", (source,)
            )
    with pytest.raises(ValueError, match="keyword"):
        if op == "clone":
            service.clone_world_book(source, "destination")
        elif op == "add":
            service.bulk_add_entries(existing, rows)
        else:
            service.import_world_book({"name": "destination", "entries": rows}, merge_on_conflict=op == "merge")
    if existing:
        assert contents(handles(), existing) == ["original"]  # nosec B101
    else:
        assert handles().get_world_book(name="destination") is None  # nosec B101


def test_scoped_bulk_normalizes_flags_priority_and_preserves_caller_rollback(handles):
    service = handles()
    book = service.create_world_book("scoped")
    other = service.create_world_book("excluded")
    e1 = service.add_entry(book, ["one"], "one", enabled=True, priority=5)
    e2 = service.add_entry(other, ["other"], "other", enabled=True)
    with pytest.raises(RuntimeError, match="rollback caller"):
        with service.db.transaction():
            assert service.bulk_update_entries(book, [e1, e2, e1], enabled="false", priority=500) == 1  # nosec B101
            assert service.get_entry(e1)["enabled"] is False  # nosec B101
            assert service.get_entry(e1)["priority"] == 100  # nosec B101
            assert service.get_entry(e2)["enabled"] is True  # nosec B101
            raise RuntimeError("rollback caller")
    visible = handles().get_entry(e1)
    assert (visible["enabled"], visible["priority"]) == (True, 5)  # nosec B101


@pytest.mark.parametrize("operation", ["disable", "delete"])
def test_native_row_local_rejection_returns_the_bad_id_and_applies_other_valid_rows(api, operation):
    service, client = api
    db = service.db
    book = service.create_world_book("row constraints")
    ids = [service.add_entry(book, [str(i)], str(i)) for i in range(5)]
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute(
                "CREATE FUNCTION reject_one_change() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN RAISE EXCEPTION USING ERRCODE='23514', MESSAGE='entry is pinned'; END $$"
            )
            conn.execute(
                "CREATE TRIGGER reject_one_change BEFORE UPDATE OR DELETE ON world_book_entries "
                "FOR EACH ROW WHEN (OLD.content='2') EXECUTE FUNCTION reject_one_change()"
            )
        elif operation == "disable":
            conn.execute(
                "CREATE TRIGGER reject_one_change BEFORE UPDATE ON world_book_entries WHEN OLD.content='2' "
                "BEGIN SELECT RAISE(ABORT, 'entry is pinned'); END"
            )
        else:
            conn.execute(
                "CREATE TRIGGER reject_one_change BEFORE DELETE ON world_book_entries WHEN OLD.content='2' "
                "BEGIN SELECT RAISE(ABORT, 'entry is pinned'); END"
            )
    response = client.post(f"{ROOT}/entries/bulk", json={"operation": operation, "entry_ids": [*ids, ids[2], -1]})
    assert response.status_code == 200, response.text  # nosec B101
    result = response.json()
    assert (result["affected_count"], result["failed_ids"]) == (4, [ids[2], -1])  # nosec B101
    assert service.get_entry(ids[2])["enabled"] is True  # nosec B101
    for idx in (ids[0], ids[-1]):
        row = service.get_entry(idx)
        assert row is None if operation == "delete" else row["enabled"] is False  # nosec B101


def test_unexpected_storage_error_rolls_back_earlier_update_batches(api, handles, monkeypatch):
    service, client = api
    book = service.create_world_book("interrupted")
    ids = [service.add_entry(book, [str(i)], str(i)) for i in range(5)]
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.world_book_manager._WORLD_BOOK_BATCH_SIZE", 2, raising=False
    )
    with service.db.transaction() as conn:
        if service.db.backend_type == BackendType.POSTGRESQL:
            conn.execute(
                "CREATE FUNCTION interrupt_update() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN RAISE EXCEPTION 'write interrupted'; END $$"
            )
            conn.execute(
                "CREATE TRIGGER interrupt_update BEFORE UPDATE ON world_book_entries FOR EACH ROW "
                "WHEN (OLD.content='2') EXECUTE FUNCTION interrupt_update()"
            )
        else:
            conn.execute(
                "CREATE TRIGGER interrupt_update BEFORE UPDATE ON world_book_entries WHEN OLD.content='2' "
                "BEGIN SELECT abs(-9223372036854775808); END"
            )
    response = client.post(f"{ROOT}/entries/bulk", json={"operation": "disable", "entry_ids": ids})
    assert response.status_code == 500  # nosec B101
    assert all(row["enabled"] for row in handles().get_entries(book))  # nosec B101


def test_soft_deleted_book_is_never_merged_cloned_or_appended(handles):
    service = handles()
    book = service.create_world_book("archived")
    original = service.add_entry(book, ["retained"], "still here")
    service.delete_world_book(book)
    with pytest.raises(ConflictError):
        service.import_world_book({"name": " archived ", "entries": [entry()]}, merge_on_conflict=True)
    with pytest.raises(ValueError, match="not found"):
        service.bulk_add_entries(book, [entry()])
    with pytest.raises(ValueError, match="not found"):
        service.clone_world_book(book, "clone")
    with service.db.transaction() as conn:
        found = conn.execute("SELECT id, content FROM world_book_entries WHERE world_book_id = ?", (book,)).fetchall()
    assert [(r["id"], r["content"]) for r in found] == [(original, "still here")]  # nosec B101
    assert service.get_world_book(name="clone") is None  # nosec B101


def test_sqlite_bulk_honors_the_native_limit_on_bound_parameters(tmp_path):
    db = CharactersRAGDB(tmp_path / "bind-limit.sqlite", client_id="1")
    try:
        service = WorldBookService(db)
        book = service.import_world_book({"name": "low bind limit", "entries": [entry(str(i)) for i in range(70)]})
        ids = [r["id"] for r in service.get_entries(book)]
        db.get_connection().setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16)
        assert service.bulk_update_entries(book, ids + ids, enabled=False, priority=999) == len(ids)  # nosec B101
        assert all(not r["enabled"] and r["priority"] == 100 for r in service.get_entries(book))  # nosec B101
    finally:
        db.close_all_connections()


def test_clone_world_book_reads_live_database_rows_despite_stale_entry_cache(handles):
    service = handles()
    source = service.create_world_book("cached source")
    stale_id = service.add_entry(source, ["stale"], "stale content", priority=10)
    # Warm service._entry_cache with the initial row.
    assert contents(service, source) == ["stale content"]  # nosec B101
    assert source in service._entry_cache  # nosec B101

    # Mutate the source book via an independent handle so service._entry_cache stays stale.
    external = handles()
    assert external.update_entry(stale_id, content="updated live content") is True  # nosec B101
    external.add_entry(
        source,
        ["fresh"],
        "fresh live content",
        priority=20,
        metadata={"custom": "kept", "recursive_scanning": True},
    )

    cloned_id = service.clone_world_book(source, "cloned from live rows")
    cloned_entries = handles().get_entries(cloned_id)
    assert [row["content"] for row in cloned_entries] == [
        "fresh live content",
        "updated live content",
    ]  # nosec B101
    assert cloned_entries[0]["metadata"] == {"custom": "kept", "recursive_scanning": True}  # nosec B101


def test_batch_entry_mutations_invalidate_shared_world_book_cache_same_second(handles):
    writer = handles()
    reader = handles()
    book_id = writer.create_world_book("shared cache book")
    writer.add_entry(book_id, ["initial"], "Initial lore entry.", priority=10)

    # Warm reader's shared book and entry caches.
    initial_ctx = reader.process_context(text="initial", world_book_ids=[book_id])
    assert "Initial lore entry." in initial_ctx["processed_context"]  # nosec B101

    # 1. bulk_add_entries must bump book stamp so reader invalidates same-second cache.
    assert writer.bulk_add_entries(book_id, [entry("bulk_added", priority=20)]) == {"added": 1}  # nosec B101
    after_bulk_add = reader.process_context(text="bulk_added", world_book_ids=[book_id])
    assert "bulk_added" in after_bulk_add["processed_context"]  # nosec B101

    # 2. Non-empty merge import must bump book stamp so reader invalidates same-second cache.
    merged = writer.import_world_book_with_outcome(
        {"world_book": {"name": "shared cache book"}, "entries": [entry("merged_lore", priority=25)]},
        merge_on_conflict=True,
    )
    assert merged["merged"] is True and merged["entries_imported"] == 1  # nosec B101
    after_merge = reader.process_context(text="merged_lore", world_book_ids=[book_id])
    assert "merged_lore" in after_merge["processed_context"]  # nosec B101

    # 3. mutate_entries disable/enable/delete must bump book stamp so reader invalidates same-second cache.
    merged_entry = next(r for r in writer.get_entries(book_id) if r["content"] == "merged_lore")
    assert writer.mutate_entries([merged_entry["id"]], enabled=False) == {merged_entry["id"]}  # nosec B101
    after_disable = reader.process_context(text="merged_lore", world_book_ids=[book_id])
    assert after_disable["processed_context"] == ""  # nosec B101

    assert writer.mutate_entries([merged_entry["id"]], enabled=True) == {merged_entry["id"]}  # nosec B101
    after_enable = reader.process_context(text="merged_lore", world_book_ids=[book_id])
    assert "merged_lore" in after_enable["processed_context"]  # nosec B101

    assert writer.mutate_entries([merged_entry["id"]], delete=True) == {merged_entry["id"]}  # nosec B101
    after_delete = reader.process_context(text="merged_lore", world_book_ids=[book_id])
    assert after_delete["processed_context"] == ""  # nosec B101


def test_entry_clear_content_is_readable_on_every_route(api):
    service, client = api
    book = service.create_world_book("Editable")
    idx = service.add_entry(book, ["harbor"], "original")

    edited = client.put(f"{ROOT}/entries/{idx}", json={"content": ""})
    assert edited.status_code == 200, edited.text  # nosec B101
    assert edited.json()["content"] == ""  # nosec B101
    for suffix in ("", "/entries", "/export"):
        response = client.get(f"{ROOT}/{book}{suffix}")
        assert response.status_code == 200, response.text  # nosec B101
        assert response.json()["entries"][0]["content"] == ""  # nosec B101


def test_entry_blank_keywords_rejected_before_writes(api, handles):
    service, client = api
    book = service.create_world_book("Blank keywords")
    idx = service.add_entry(book, ["harbor"], "original")
    version = service.get_world_book(book)["version"]

    created = client.post(f"{ROOT}/{book}/entries", json={"content": "bad", "keywords": ["", " "]})
    assert created.status_code == 400, created.text  # nosec B101
    edited = client.put(f"{ROOT}/entries/{idx}", json={"keywords": ["valid", "\t"], "content": "bad"})
    assert edited.status_code == 400, edited.text  # nosec B101
    with pytest.raises(InputError, match="keyword"):
        service.bulk_add_entries(book, [entry("first"), {"keywords": [" "], "content": "bad", "regex_match": True}])

    reader = handles()
    assert reader.get_world_book(book)["version"] == version  # nosec B101
    assert contents(reader, book) == ["original"]  # nosec B101


def test_entry_legacy_blank_keywords_remain_readable_but_never_activate(api):
    service, client = api
    book = service.create_world_book("Legacy")
    idx = service.add_entry(book, ["harbor"], "lore", whole_word_match=False)
    with service.db.transaction() as conn:
        conn.execute("UPDATE world_book_entries SET keywords = ? WHERE id = ?", ('["", "  "]', idx))

    response = client.get(f"{ROOT}/{book}")
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["entries"][0]["keywords"] == ["", "  "]  # nosec B101
    assert service.process_context("no  match", book) == []  # nosec B101


def test_entry_regex_switch_validates_stored_keywords_and_allows_replacement(api, handles):
    service, client = api
    book = service.create_world_book("Mode change")
    idx = service.add_entry(book, ["["], "lore", whole_word_match=False)
    version = service.get_world_book(book)["version"]
    invalid = {"keywords": ["["], "content": "lore", "regex_match": True}
    created = client.post(f"{ROOT}/{book}/entries", json=invalid)
    switched = client.put(f"{ROOT}/entries/{idx}", json={"regex_match": True})
    assert created.status_code == switched.status_code == 400, switched.text  # nosec B101
    assert switched.json()["detail"] == created.json()["detail"]  # nosec B101

    reader = handles()
    assert reader.get_world_book(book)["version"] == version  # nosec B101
    assert reader.process_context("a [ mark", book)[0]["id"] == idx  # nosec B101

    replacement = {"keywords": [r"harbou?r"], "regex_match": True}
    edited = client.put(f"{ROOT}/entries/{idx}", json=replacement)
    assert edited.status_code == 200, edited.text  # nosec B101
    assert reader.process_context("harbour", book)[0]["id"] == idx  # nosec B101
    assert reader.process_context("a [ mark", book) == []  # nosec B101


def test_entry_concurrent_sparse_updates_validate_the_pair_that_will_commit(handles):
    writers = [handles(), handles()]
    book = writers[0].create_world_book("Concurrent edits")
    idx = writers[0].add_entry(book, ["harbor"], "lore")
    start = Barrier(2)

    def edit(index: int) -> bool:
        service = writers[index]
        start.wait(timeout=10)
        try:
            if index == 0:
                return service.update_entry(idx, regex_match=True)
            return service.update_entry(idx, keywords=["["])
        except InputError:
            return False
        finally:
            service.db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        accepted = list(pool.map(edit, [0, 1]))
    assert sum(accepted) == 1  # nosec B101
    saved = handles().get_entry(idx)
    assert saved["regex_match"] is accepted[0]  # nosec B101
    assert saved["keywords"] == (["["] if accepted[1] else ["harbor"])  # nosec B101
