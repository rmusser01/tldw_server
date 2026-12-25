"""Native named workspaces, authenticated device selection, and conditional receipt replay."""

from uuid import UUID, uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 - shared fixture


@pytest.fixture(params=["sqlite", "postgres"])
def db(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    owner = CharactersRAGDB(tmp_path / "workspaces.db", "300001", backend=backend)
    try:
        yield owner
    finally:
        owner.close_all_connections()


def test_native_workspace_revisions_are_conditional_atomic_and_owner_scoped(db):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    native = db.workspace_store
    native.upsert_workspace("local-a", "My research", description="Private notes")
    native.upsert_workspace("workspace-default", "Default")
    dev = ("home", "laptop")
    start = exchange.selection(db, *dev)
    assert not start["selected"]
    epoch = start["owner_epoch"]
    with pytest.raises(BookmarkSelectionError):
        exchange.scan(db, *dev, epoch, None, 10)
    assert exchange.selection(db, *dev, enable_epoch=epoch)["selected"]
    page = exchange.scan(db, *dev, epoch, None, 10)
    assert page["held"] == 0 and page["next"] is None
    (item,) = page["items"]
    assert str(UUID(item["id"])) == item["id"] and item["id"] != "local-a"
    assert item["record"] == {"v": 1, "name": "My research", "description": "Private notes", "archived": False}
    remote = {**item["record"], "archived": True, "description": "Edited on the laptop"}
    identity = str(uuid4())
    result = exchange.put(db, *dev, epoch, item["id"], identity, item["head"], remote)
    assert native.get_workspace("local-a")["description"] == remote["description"]
    saved = native.get_workspace("local-a")
    assert saved["archived"] and saved["version"] == 2
    native.update_workspace("local-a", {"name": "Changed at home", "archived": False}, saved["version"])
    current = exchange.scan(db, *dev, epoch, None, 10)["items"][0]
    assert current["record"]["name"] == "Changed at home" and not current["record"]["archived"]
    assert exchange.ancestry(db, *dev, epoch, item["id"], current["head"], result["head"])["descends"]
    assert exchange.put(db, *dev, epoch, item["id"], identity, item["head"], remote) == result
    with pytest.raises(BookmarkConflict):
        exchange.put(db, *dev, epoch, item["id"], str(uuid4()), item["head"], remote)
    with pytest.raises(BookmarkConflict):
        exchange.put(db, *dev, epoch, item["id"], identity, item["head"], item["record"])
    with pytest.raises(BookmarkSelectionError):
        exchange.scan(db, "home", "other-device", epoch, None, 10)


def test_peer_created_workspace_preserves_a_deleted_identity_and_local_authority(db):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    dev = ("home", "phone")
    epoch = exchange.selection(db, *dev)["owner_epoch"]
    exchange.selection(db, *dev, enable_epoch=epoch)
    uid, mutation = str(uuid4()), str(uuid4())
    record = {"v": 1, "name": "Peer space", "description": "", "archived": True}
    first = exchange.put(db, *dev, epoch, uid, mutation, None, record)
    (workspace,) = db.workspace_store.list_workspaces()
    assert workspace["id"] != uid and workspace["archived"] and workspace["assistant_defaults_explicit_none"]
    db.workspace_store.delete_workspace(workspace["id"], workspace["version"])
    assert not exchange.scan(db, *dev, epoch, None, 10)["items"]
    assert exchange.put(db, *dev, epoch, uid, mutation, None, record) == first
    for expected in (None, first["head"]):
        with pytest.raises(BookmarkConflict):
            exchange.put(db, *dev, epoch, uid, str(uuid4()), expected, record)
    assert db.workspace_store.get_workspace(workspace["id"]) is None


def test_workspace_wire_preserves_native_text_or_holds_the_whole_record():
    from tldw_Server_API.app.core.Sync_Contracts.owned_workspaces import validate_record

    record = {"v": 1, "name": "Δ", "description": "a\nb", "archived": False}
    assert validate_record(record) == record
    for extra in (
        {"archived": 1},
        {"v": True},
        {"name": ""},
        {"name": " Δ"},
        {"description": "ends "},
        {"description": "x\u0000y"},
        {"folder": "/not-portable"},
        {"description": "文" * 22000},
    ):
        with pytest.raises(ValueError):
            validate_record({**record, **extra})


def test_enrolled_sqlite_owner_includes_legacy_writer_without_reassigning_it(tmp_path):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    path = tmp_path / "owned.db"
    native = CharactersRAGDB(path, "old-desktop", owner_user_id="300001")
    native.workspace_store.upsert_workspace("old-native", "Before account-scoped writers")
    native.close_all_connections()
    owner = CharactersRAGDB(path, "300001", owner_user_id="300001")
    try:
        epoch = exchange.selection(owner, "home", "dev")["owner_epoch"]
        exchange.selection(owner, "home", "dev", enable_epoch=epoch)
        (item,) = exchange.scan(owner, "home", "dev", epoch, None, 10)["items"]
        owner.workspace_store.update_workspace("old-native", {"name": "An ordinary edit"}, expected_version=1)
        (current,) = exchange.scan(owner, "home", "dev", epoch, None, 10)["items"]
        assert current["id"] == item["id"] and current["head"] != item["head"]
        assert exchange.ancestry(owner, "home", "dev", epoch, item["id"], current["head"], item["head"])["descends"]
        peer = {**current["record"], "description": "Updated by this device"}
        exchange.put(owner, "home", "dev", epoch, item["id"], str(uuid4()), current["head"], peer)
        assert owner.workspace_store.get_workspace("old-native")["client_id"] == "old-desktop"
    finally:
        owner.close_all_connections()
    wrong = CharactersRAGDB(path, "300002")
    try:
        with pytest.raises(BookmarkSelectionError):
            exchange.selection(wrong, "home2", "other")
    finally:
        wrong.close_all_connections()


def test_active_name_collision_can_be_retried_after_an_owner_rename(db):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    db.workspace_store.upsert_workspace("original", "Straße")
    dev = ("home", "phone")
    epoch = exchange.selection(db, *dev)["owner_epoch"]
    exchange.selection(db, *dev, enable_epoch=epoch)
    (original,) = exchange.scan(db, *dev, epoch, None, 10)["items"]
    uid, mutation = str(uuid4()), str(uuid4())
    record = {"v": 1, "name": "STRASSE", "description": "", "archived": False}
    with pytest.raises(BookmarkConflict):
        exchange.put(db, *dev, epoch, uid, mutation, None, record)
    assert len(db.workspace_store.list_workspaces()) == 1
    db.workspace_store.update_workspace("original", {"name": "Published"}, 1)
    result = exchange.put(db, *dev, epoch, uid, mutation, None, record)
    assert result["id"] != original["id"]
    assert len(db.workspace_store.list_workspaces()) == 2


def test_first_link_bounds_pages_and_reports_nonportable_native_text(db):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    for suffix, name in (("a", "First"), ("b", "Second"), ("c", "Trailing ")):
        db.workspace_store.upsert_workspace(suffix, name)
    dev = ("home", "phone")
    epoch = exchange.selection(db, *dev)["owner_epoch"]
    exchange.selection(db, *dev, enable_epoch=epoch)
    first = exchange.scan(db, *dev, epoch, None, 1)
    assert [r["record"]["name"] for r in first["items"]] == ["First"]
    db.workspace_store.update_workspace("b", {"name": "Changed mid-scan"}, 1)
    db.workspace_store.upsert_workspace("d", "Added mid-scan")
    following = exchange.scan(db, *dev, epoch, first["next"], 5)
    assert following["next"] is None and following["held"] == 1
    assert [r["record"]["name"] for r in following["items"]] == ["Changed mid-scan"]
    assert [r["record"]["name"] for r in exchange.scan(db, *dev, epoch, None, 5)["items"]] == [
        "First",
        "Changed mid-scan",
        "Added mid-scan",
    ]
    with pytest.raises(ValueError):
        exchange.scan(db, *dev, epoch, first["next"] + "0", 5)


def test_failed_receipt_leaves_no_native_workspace_or_mapping(tmp_path):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    db = CharactersRAGDB(tmp_path / "rollback.db", "300001")
    try:
        dev = ("home", "phone")
        epoch = exchange.selection(db, *dev)["owner_epoch"]
        exchange.selection(db, *dev, enable_epoch=epoch)
        uid, mutation = str(uuid4()), str(uuid4())
        record = {"v": 1, "name": "To be committed", "description": "", "archived": False}
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_receipt BEFORE INSERT ON owned_workspace_receipts
                         BEGIN SELECT RAISE(ABORT,'simulated receipt failure'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="simulated receipt failure"):
            exchange.put(db, *dev, epoch, uid, mutation, None, record)
        assert db.workspace_store.list_workspaces() == []
        with db.transaction() as conn:
            assert conn.execute("SELECT COUNT(*) FROM owned_workspace_items").fetchone()[0] == 0
            conn.execute("DROP TRIGGER fail_receipt")
        assert exchange.put(db, *dev, epoch, uid, mutation, None, record)["record"] == record
    finally:
        db.close_all_connections()


def test_preexisting_duplicate_native_names_can_still_update_their_own_descriptions(db):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    for uid in ("original-1", "original-2"):
        db.workspace_store.upsert_workspace(uid, "A duplicate")
    dev = ("home", "phone")
    epoch = exchange.selection(db, *dev)["owner_epoch"]
    exchange.selection(db, *dev, enable_epoch=epoch)
    original = exchange.scan(db, *dev, epoch, None, 10)["items"]
    assert len(original) == 2 and original[0]["id"] != original[1]["id"]
    first = original[0]
    ws = db.workspace_store.get_workspace("original-1")
    db.workspace_store.update_workspace("original-1", {"banner_title": "Visible only at home"}, ws["version"])
    result = exchange.put(
        db, *dev, epoch, first["id"], str(uuid4()), first["head"], {**first["record"], "description": "Authored"}
    )
    assert result["head"] != first["head"]
    ws = db.workspace_store.get_workspace("original-1")
    assert ws["banner_title"] == "Visible only at home" and ws["description"] == "Authored"
    assert db.workspace_store.get_workspace("original-2")["description"] is None


def test_restored_sqlite_branches_with_equal_edits_require_their_own_ancestry(tmp_path):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    first_path, other_path = tmp_path / "original.db", tmp_path / "restored.db"
    db = CharactersRAGDB(first_path, "300001")
    dev = ("home", "phone")
    try:
        db.workspace_store.upsert_workspace("local", "First")
        epoch = exchange.selection(db, *dev)["owner_epoch"]
        exchange.selection(db, *dev, enable_epoch=epoch)
        (original,) = exchange.scan(db, *dev, epoch, None, 10)["items"]
    finally:
        db.close_all_connections()
    with closing(sqlite3.connect(first_path)) as first, closing(sqlite3.connect(other_path)) as backup:
        first.backup(backup)
    heads = []
    for path in (first_path, other_path):
        db = CharactersRAGDB(path, "300001")
        try:
            db.workspace_store.update_workspace("local", {"name": "Same text on both"}, 1)
            (row,) = exchange.scan(db, *dev, epoch, None, 10)["items"]
            assert row["id"] == original["id"]
            assert exchange.ancestry(db, *dev, epoch, row["id"], row["head"], original["head"])["descends"]
            if heads:
                assert not exchange.ancestry(db, *dev, epoch, row["id"], row["head"], heads[0])["descends"]
            heads.append(row["head"])
        finally:
            db.close_all_connections()
    assert heads[0] != heads[1]


def test_generated_native_identity_collision_never_adopts_an_existing_workspace(db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    occupied = uuid4()
    db.workspace_store.upsert_workspace(str(occupied), "Existing")
    dev = ("home", "phone")
    epoch = exchange.selection(db, *dev)["owner_epoch"]
    exchange.selection(db, *dev, enable_epoch=epoch)
    uid, mutation = str(uuid4()), str(uuid4())
    record = {"v": 1, "name": "Incoming", "description": "", "archived": True}
    with monkeypatch.context() as collision:
        collision.setattr(exchange, "uuid4", lambda: occupied)
        with pytest.raises(ConflictError):
            exchange.put(db, *dev, epoch, uid, mutation, None, record)
    assert db.workspace_store.get_workspace(str(occupied))["name"] == "Existing"
    assert exchange.put(db, *dev, epoch, uid, mutation, None, record)["id"] == uid
    assert len(db.workspace_store.list_workspaces()) == 2


def test_postgres_serving_role_exchanges_only_the_authenticated_owners_rows(request):
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as exchange

    # This role has access to application tables and sequences, and no DDL or RLS bypass.
    backend = request.getfixturevalue("migrated_runtime").backend
    other = CharactersRAGDB(":memory:", "202", backend=backend)
    owner = CharactersRAGDB(":memory:", "101", backend=backend)
    try:
        with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False):
            other.workspace_store.upsert_workspace("recipient-owned", "Other account")
            other_epoch = exchange.selection(other, "other-home", "other-device")["owner_epoch"]
            exchange.selection(other, "other-home", "other-device", enable_epoch=other_epoch)
            (private,) = exchange.scan(other, "other-home", "other-device", other_epoch, None, 1)["items"]
        with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
            epoch = exchange.selection(owner, "home", "dev")["owner_epoch"]
            exchange.selection(owner, "home", "dev", enable_epoch=epoch)
            assert not exchange.scan(owner, "home", "dev", epoch, None, 100)["items"]
            with owner.transaction() as conn:
                assert (
                    conn.execute("SELECT * FROM owned_workspace_items WHERE portable_id=?", (private["id"],)).fetchone()
                    is None
                )
            record = {"v": 1, "name": "Home", "description": "Authored here", "archived": False}
            assert (
                exchange.put(owner, "home", "dev", epoch, str(uuid4()), str(uuid4()), None, record)["record"] == record
            )
        with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False):
            assert exchange.scan(other, "other-home", "other-device", other_epoch, None, 10)["items"] == [private]
    finally:
        owner.close_all_connections()
        other.close_all_connections()
