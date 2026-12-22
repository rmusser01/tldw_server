"""Tag mutations preserve real SQLite and PostgreSQL row/transaction contracts."""

import json
import sqlite3
import sys
import uuid
from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import flashcards
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware, chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.Flashcards.apkg_exporter import export_apkg_from_rows

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def tags_db(request, tmp_path):
    """Use the official per-test PostgreSQL fixture and a real SQLite control."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "tags.db", client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _card(db, *, linked=False):
    card = db.flashcard_store.add_flashcard({"front": "Marker?", "back": "Amber"})
    if linked:
        # Establish real existing links through the normal first-update path.
        assert db.flashcard_store.update_flashcard(card, {}, expected_version=1, tags=["Old", "Keep"])
    return card


def _tags(db, card):
    return sorted(row["keyword"] for row in db.flashcard_store.get_keywords_for_flashcard(card))


@pytest.mark.parametrize("format_name", ["tsv", "json", "apkg"])
@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_http_flashcard_import_is_atomic_per_row(request, tmp_path, engine, format_name, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    db = CharactersRAGDB(tmp_path / "text-import.db", client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    db.merge_keywords(
        source_keyword_id=db.add_keyword("Old"),
        target_keyword_id=db.add_keyword("Current"),
        expected_source_version=1,
    )
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router)
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[flashcards.get_auth_principal] = lambda: object()
    store = db.flashcard_store
    insert = store.add_flashcard
    attempted = []

    def fail_second(data):
        uid = insert(data)
        attempted.append(uid)
        if len(attempted) == 2:
            assert _tags(db, uid) == ["Temporary"]
            raise CharactersRAGDBError("Injected after tags")
        return uid

    def upload(client, *, retry=False):
        if format_name == "tsv":
            second = "Retry\tTwo\tB\tTemporary"
            content = second if retry else "Keep\tOne\tA\tOld Current\n" + second
            return client.post("/flashcards/import", json={"content": content})
        if format_name == "apkg":
            cards = [
                {"deck_name": "Keep", "front": "One", "back": "A", "tags_json": json.dumps(["Old", "Current"])},
                {"deck_name": "Retry", "front": "Two", "back": "B", "tags_json": json.dumps(["Temporary"])},
            ]
            archive = export_apkg_from_rows(cards[1:] if retry else cards)
            return client.post("/flashcards/import/apkg", files={"file": ("cards.apkg", archive, "application/apkg")})
        rows = [
            {"deck": "Keep", "front": "One", "back": "A", "tags": ["Old", "Current"]},
            {"deck_name": "Retry", "question": "Two", "answer": "B", "tags": "Temporary"},
        ]
        content = json.dumps({"items": rows[1:]}) if retry else "\n".join(map(json.dumps, rows))
        return client.post("/flashcards/import/json", files={"file": ("cards.json", content, "application/json")})

    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(store, "add_flashcard", fail_second)
            response = upload(client)
        assert response.status_code == 500, response.text
        first, failed = attempted
        with chacha_operation(independent=True):
            assert store.get_deck_by_name("Retry", include_deleted=True) is None
            assert store.get_flashcard(failed) is None
            assert _tags(db, failed) == []
            assert db.get_keyword_by_text("Temporary") is None
            assert store.get_deck_by_name("Default", include_deleted=True) is None
            if format_name == "apkg":
                # An archive is one unit, so the earlier card is rolled back too.
                assert store.get_flashcard(first) is None
                assert _tags(db, first) == []
                assert store.get_deck_by_name("Keep", include_deleted=True) is None
            else:
                row = store.get_flashcard(first)
                assert row["deck_id"] == store.get_deck_by_name("Keep")["id"]
                assert row["version"] == 1
                assert json.loads(row["tags_json"]) == _tags(db, first) == ["Current"]
        retry = upload(client, retry=True)
        assert retry.status_code == 200, retry.text
        item, = retry.json()["items"]
        with chacha_operation(independent=True):
            assert store.get_deck_by_name("Retry")["id"] == item["deck_id"]
            saved = store.get_flashcard(item["uuid"])
            assert saved["deck_id"] == item["deck_id"]
            assert saved["version"] == 1
            assert json.loads(saved["tags_json"]) == ["Temporary"]
            assert _tags(db, item["uuid"]) == ["Temporary"]


def test_apkg_attachment_joins_tagged_card_transaction(tags_db, monkeypatch):
    store = tags_db.flashcard_store
    asset = store.add_flashcard_asset(image_bytes=b"staged", mime_type="image/png")
    data = {"front": f"![Slide](flashcard-asset://{asset})", "back": "A", "tags_json": '["Slide"]'}
    decks = {}
    attach = store._reconcile_flashcard_assets_locked

    def fail_after_attachment(conn, uid, references):
        attach(conn, uid, references)
        assert store.get_flashcard_asset(asset)["card_uuid"] == uid
        assert _tags(tags_db, uid) == ["Slide"]
        raise CharactersRAGDBError("Injected after attachment")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_reconcile_flashcard_assets_locked", fail_after_attachment)
        with pytest.raises(CharactersRAGDBError, match="Injected after attachment"):
            flashcards._import_flashcard_row(tags_db, decks, "Slides", None, data)
    with chacha_operation(independent=True):
        assert store.get_flashcard_asset(asset)["card_uuid"] is None
        assert store.list_flashcards(include_deleted=True) == []
        assert store.get_deck_by_name("Slides", include_deleted=True) is None
        assert tags_db.get_keyword_by_text("Slide") is None
    item = flashcards._import_flashcard_row(tags_db, decks, "Slides", None, data)
    with chacha_operation(independent=True):
        assert store.get_flashcard_asset(asset)["card_uuid"] == item["uuid"]
        assert _tags(tags_db, item["uuid"]) == ["Slide"]


def test_text_import_cache_tracks_only_durable_rows(tags_db, monkeypatch):
    db = tags_db
    decks = {}
    data = {"front": "One", "back": "A"}
    store = db.flashcard_store
    insert = store.add_flashcard
    publication = db._keyword_publication

    def fail_after_insert(payload):
        insert(payload)
        raise CharactersRAGDBError("Injected after untagged insert")

    with monkeypatch.context() as patch:
        patch.setattr(store, "add_flashcard", fail_after_insert)
        with pytest.raises(CharactersRAGDBError, match="Injected after untagged insert"):
            flashcards._import_flashcard_row(db, decks, "Default", None, data)
    assert decks == {}
    with chacha_operation(independent=True):
        assert store.get_deck_by_name("Default", include_deleted=True) is None
        assert store.list_flashcards(include_deleted=True) == []

    @contextmanager
    def fail_cleanup():
        with publication() as conn:
            yield conn
        raise KeywordPublicationCommittedCleanupError("Injected after commit")

    monkeypatch.setattr(db, "_keyword_publication", fail_cleanup)
    item = flashcards._import_flashcard_row(db, decks, "Default", None, {**data, "tags_json": '["Kept"]'})
    with chacha_operation(independent=True):
        assert decks == {"Default": item["deck_id"]}
        assert store.get_flashcard(item["uuid"])["deck_id"] == item["deck_id"]
        assert _tags(db, item["uuid"]) == ["Kept"]


@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_http_flashcard_create_is_atomic(request, tmp_path, engine, monkeypatch):
    """Both HTTP create routes publish tags and attachments with the full request."""
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    db = CharactersRAGDB(tmp_path / "create.db", client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    db.merge_keywords(
        source_keyword_id=db.add_keyword("Old"),
        target_keyword_id=db.add_keyword("Current"),
        expected_source_version=1,
    )
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router)
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    store = db.flashcard_store
    attach = store._reconcile_flashcard_assets_locked
    with TestClient(app) as client:
        def check_request(bulk):
            path = "/flashcards/bulk" if bulk else "/flashcards"
            tag = "Batch" if bulk else "Single"
            assets = [store.add_flashcard_asset(image_bytes=b"image", mime_type="image/png")
                      for _ in range(2 if bulk else 1)]
            cards = [
                {"front": f"![Slide](flashcard-asset://{asset})", "back": str(i), "tags": ["Old", "Current", tag]}
                for i, asset in enumerate(assets)
            ]
            payload = cards if bulk else cards[0]
            attempted = []

            def fail_last(conn, uid, references):
                attach(conn, uid, references)
                attempted.append(uid)
                if len(attempted) == len(cards):
                    assert tag in _tags(db, uid)
                    assert store.get_flashcard_asset(assets[-1])["card_uuid"] == uid
                    raise CharactersRAGDBError("Injected after attachment")

            with monkeypatch.context() as patch:
                patch.setattr(store, "_reconcile_flashcard_assets_locked", fail_last)
                failure = client.post(path, json=payload)
            assert failure.status_code == 500, failure.text
            with chacha_operation(independent=True):
                assert len(attempted) == len(cards)
                for uid, asset in zip(attempted, assets, strict=True):
                    assert store.get_flashcard(uid) is None
                    assert _tags(db, uid) == []
                    assert store.get_flashcard_asset(asset)["card_uuid"] is None
                assert db.get_keyword_by_text(tag) is None

            response = client.post(path, json=payload)
            assert response.status_code == 200, response.text
            items = response.json()["items"] if bulk else [response.json()]
            with chacha_operation(independent=True):
                for i, (item, asset) in enumerate(zip(items, assets, strict=True)):
                    uid = item["uuid"]
                    assert item["back"] == str(i)
                    assert item["version"] == 1
                    assert store.get_flashcard_asset(asset)["card_uuid"] == uid
                    assert sorted(json.loads(store.get_flashcard(uid)["tags_json"])) == sorted(["Current", tag])
                    assert _tags(db, uid) == sorted(["Current", tag])

        check_request(False)
        check_request(True)


def test_bulk_creation_requires_complete_lookup_and_acknowledges_commit(tmp_path, monkeypatch):
    db = CharactersRAGDB(tmp_path / "bulk.db", client_id="1")
    store = db.flashcard_store
    publication = db._keyword_publication
    payload = [
        flashcards.FlashcardCreate(front="First", back="A"),
        flashcards.FlashcardCreate(front="Second", back="B", tags=["Mixed"]),
    ]

    @contextmanager
    def fail_cleanup():
        with publication() as conn:
            yield conn
        raise KeywordPublicationCommittedCleanupError("Injected after commit")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(store, "get_flashcards_by_uuids", lambda ids: [store.get_flashcard(ids[0])])
            with pytest.raises(flashcards.HTTPException) as exc:
                flashcards.create_flashcards_bulk(payload, db)
            assert exc.value.status_code == 500
        with chacha_operation(independent=True):
            assert store.list_flashcards(include_deleted=True) == []
            assert db.get_keyword_by_text("Mixed") is None

        monkeypatch.setattr(db, "_keyword_publication", fail_cleanup)
        result = flashcards.create_flashcards_bulk(payload, db)
        assert [card["front"] for card in result["items"]] == ["First", "Second"]
        with chacha_operation(independent=True):
            assert len(store.list_flashcards()) == 2
            assert _tags(db, result["items"][1]["uuid"]) == ["Mixed"]
    finally:
        db.close_all_connections()


def test_http_create_with_tags_populates_actual_keyword_links(tags_db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router)
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: tags_db
    with TestClient(app, raise_server_exceptions=False) as client:
        result = client.post("/flashcards", json={"front": "Marker?", "back": "Amber", "tags": ["Citrine"]})
    assert result.status_code == 200, result.text
    card = result.json()["uuid"]
    assert _tags(tags_db, card) == ["Citrine"]
    assert json.loads(tags_db.flashcard_store.get_flashcard(card)["tags_json"]) == ["Citrine"]


@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_http_patch_settles_fields_tags_and_assets_per_card(request, tmp_path, engine, monkeypatch):
    """A late asset conflict rolls back only the affected card, including its version."""
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    db = CharactersRAGDB(tmp_path / "patch.db", client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router)
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    store = db.flashcard_store
    attach = store._reconcile_flashcard_assets_locked

    def check_request(client, bulk):
        tag = "Batch" if bulk else "Single"
        old, new = [store.add_flashcard_asset(image_bytes=b"slide", mime_type="image/png") for _ in range(2)]
        front = f"![Old](flashcard-asset://{old})"
        created = client.post("/flashcards", json={"front": front, "back": "Before", "tags": ["Original"]})
        assert created.status_code == 200, created.text
        uid = created.json()["uuid"]
        change = {"expected_version": 1, "front": f"![New](flashcard-asset://{new})", "back": "After", "tags": [tag]}
        url = "/flashcards/bulk" if bulk else f"/flashcards/{uid}"

        def patch_card():
            if bulk:
                return client.patch(url, json=[{"uuid": uid, **change}])
            return client.patch(url, json=change)

        def fail_after_attachment(conn, card_uuid, references):
            attach(conn, card_uuid, references)
            if card_uuid != uid:
                return
            assert _tags(db, uid) == [tag]
            assert store.get_flashcard_asset(old)["card_uuid"] is None
            assert store.get_flashcard_asset(new)["card_uuid"] == uid
            raise InputError("Injected after replacement")

        with chacha_operation(independent=True):
            before = store.get_flashcard(uid)
            siblings = [_card(db), _card(db)] if bulk else []
        with monkeypatch.context() as patch:
            patch.setattr(store, "_reconcile_flashcard_assets_locked", fail_after_attachment)
            if bulk:
                response = client.patch(url, json=[
                    {"uuid": siblings[0], "back": "First"},
                    {"uuid": uid, **change},
                    {"uuid": siblings[1], "back": "Last"},
                ])
                assert response.status_code == 200, response.text
                assert [r["status"] for r in response.json()["results"]] == ["updated", "validation_error", "updated"]
            else:
                assert patch_card().status_code == 400
        with chacha_operation(independent=True):
            assert store.get_flashcard(uid) == before
            assert _tags(db, uid) == ["Original"]
            assert db.get_keyword_by_text(tag) is None
            assert store.get_flashcard_asset(old)["card_uuid"] == uid
            assert store.get_flashcard_asset(new)["card_uuid"] is None
            if bulk:
                assert [store.get_flashcard(s)["back"] for s in siblings] == ["First", "Last"]

        success = patch_card()
        assert success.status_code == 200, success.text
        with chacha_operation(independent=True):
            saved = store.get_flashcard(uid)
            assert (saved["version"], saved["front"], saved["back"]) == (2, change["front"], "After")
            assert json.loads(saved["tags_json"]) == _tags(db, uid) == [tag]
            assert store.get_flashcard_asset(old)["card_uuid"] is None
            assert store.get_flashcard_asset(new)["card_uuid"] == uid
        change = {"expected_version": 2, "front": "Plain"}
        def fail_after_detach(conn, card_uuid, references):
            attach(conn, card_uuid, references)
            assert store.get_flashcard_asset(new)["card_uuid"] is None
            raise CharactersRAGDBError("Injected after detach")

        with monkeypatch.context() as patch:
            patch.setattr(store, "_reconcile_flashcard_assets_locked", fail_after_detach)
            assert patch_card().status_code == 500
        with chacha_operation(independent=True):
            assert store.get_flashcard(uid) == saved
            assert store.get_flashcard_asset(new)["card_uuid"] == uid
        assert patch_card().status_code == 200
        with chacha_operation(independent=True):
            assert store.get_flashcard(uid)["version"] == 3
            assert store.get_flashcard_asset(new)["card_uuid"] is None
            assert _tags(db, uid) == [tag]

        publication = db._keyword_publication

        @contextmanager
        def fail_cleanup():
            with publication() as conn:
                yield conn
            raise KeywordPublicationCommittedCleanupError("Injected after commit")

        change = {"expected_version": 3, "tags": []}
        with monkeypatch.context() as patch:
            patch.setattr(db, "_keyword_publication", fail_cleanup)
            cleared = patch_card()
        assert cleared.status_code == 200, cleared.text
        result = cleared.json()["results"][0]["flashcard"] if bulk else cleared.json()
        with chacha_operation(independent=True):
            assert result["version"] == store.get_flashcard(uid)["version"] == 4
            assert _tags(db, uid) == []

    with TestClient(app) as client:
        check_request(client, False)
        check_request(client, True)


def test_http_patch_replaces_existing_keyword_links(tags_db):
    card = _card(tags_db, linked=True)
    before = tags_db.flashcard_store.get_flashcard(card)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router)
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: tags_db
    with TestClient(app, raise_server_exceptions=False) as client:
        result = client.patch(f"/flashcards/{card}", json={"expected_version": before["version"], "tags": ["New"]})
    assert result.status_code == 200, result.text
    assert _tags(tags_db, card) == ["New"]
    assert json.loads(tags_db.flashcard_store.get_flashcard(card)["tags_json"]) == ["New"]
    assert result.json()["version"] == before["version"] + 1


@pytest.mark.parametrize("linked", [False, True], ids=["first-tags", "replace-tags"])
def test_http_tag_replacement_updates_links_and_json_mirror(tags_db, linked):
    db = tags_db
    card = _card(db, linked=linked)
    before = db.flashcard_store.get_flashcard(card)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router)
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    with TestClient(app, raise_server_exceptions=False) as client:
        result = client.put(f"/flashcards/{card}/tags", json={"tags": [" Keep ", "New", " "]})
    assert result.status_code == 200, result.text
    assert result.json()["version"] == before["version"] + 1
    assert _tags(db, card) == ["Keep", "New"]
    assert json.loads(db.flashcard_store.get_flashcard(card)["tags_json"]) == ["Keep", "New"]
    assert db.flashcard_store.get_flashcard(card)["front"] == before["front"]
    assert db.flashcard_store.get_flashcard(card)["back"] == before["back"]


@pytest.mark.parametrize("operation", ["setter", "update"])
def test_existing_tag_links_can_be_cleared(tags_db, operation):
    db = tags_db
    card = _card(db, linked=True)
    before = db.flashcard_store.get_flashcard(card)
    if operation == "setter":
        assert db.flashcard_store.set_flashcard_tags(card, [])
    else:
        assert db.flashcard_store.update_flashcard(card, {}, expected_version=before["version"], tags=[])
    assert _tags(db, card) == []
    assert json.loads(db.flashcard_store.get_flashcard(card)["tags_json"]) == []
    assert db.flashcard_store.get_flashcard(card)["version"] == before["version"] + 1


@pytest.mark.parametrize("operation", ["setter", "update"])
def test_tag_mutation_remains_owned_by_outer_transaction(tags_db, operation):
    db = tags_db
    card = _card(db, linked=True)
    before = db.flashcard_store.get_flashcard(card)
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db._keyword_publication():
            if operation == "setter":
                assert db.flashcard_store.set_flashcard_tags(card, ["Changed"])
            else:
                assert db.flashcard_store.update_flashcard(card, {}, expected_version=before["version"], tags=["Changed"])
            assert _tags(db, card) == ["Changed"]
            raise RuntimeError("caller rollback")
    assert db.flashcard_store.get_flashcard(card) == before
    assert _tags(db, card) == ["Keep", "Old"]


@pytest.mark.parametrize("deleted", [False, True], ids=["missing", "deleted"])
def test_tag_setter_rejects_missing_or_deleted_card(tags_db, deleted):
    db = tags_db
    card = _card(db) if deleted else str(uuid.uuid4())
    if deleted:
        assert db.flashcard_store.soft_delete_flashcard(card, expected_version=1)
    with pytest.raises(CharactersRAGDBError, match="Flashcard not found or deleted"):
        db.flashcard_store.set_flashcard_tags(card, ["Unwanted"])
    assert db.get_keyword_by_text("Unwanted") is None


def _stored_graph(db):
    with chacha_operation(independent=True):
        tables = ("flashcards", "flashcard_keywords", db._map_table_for_backend("keywords"), "sync_log")
        return tuple(
            [dict(row) for row in db.execute_query(
                f"SELECT * FROM {table} ORDER BY 1, 2",  # nosec B608 -- Fixed internal table list.
                read_only=True,
            ).fetchall()]
            for table in tables
        )


def _merge_tags(db):
    source, target = (db.get_keyword_by_text(tag) for tag in ("Old", "New"))
    return db.merge_keywords(source_keyword_id=source["id"], target_keyword_id=target["id"], expected_source_version=source["version"])


@pytest.mark.parametrize("operation", ["single", "bulk", "patch", "explicit"])
def test_tag_bearing_card_write_uses_canonical_links_and_one_row_version(tags_db, operation):
    db = tags_db
    db.add_keyword("Old")
    db.add_keyword("New")
    _merge_tags(db)
    data = {"front": "Prompt", "back": "Answer", "tags_json": '["OLD", "Keep", "new", "KEEP"]', "reverse": True}
    if operation == "single":
        cards = [db.flashcard_store.add_flashcard(data)]
    elif operation == "bulk":
        cards = db.flashcard_store.add_flashcards_bulk([data, {**data, "front": "Second"}])
    else:
        cards = [_card(db)]
        updates = {"front": "Prompt", "reverse": True, "tags_json": data["tags_json"]}
        tags = None if operation == "patch" else ["old", "Keep", "new", "KEEP"]
        assert db.flashcard_store.update_flashcard(cards[0], updates, expected_version=1, tags=tags)
    with chacha_operation(independent=True):
        for card in cards:
            stored = db.flashcard_store.get_flashcard(card)
            assert stored["version"] == (1 if operation in {"single", "bulk"} else 2)
            assert stored["front"] in {"Prompt", "Second"} and stored["reverse"]
            assert json.loads(stored["tags_json"]) == ["New", "Keep"]
            assert _tags(db, card) == ["Keep", "New"]


def test_flashcard_tags_json_integer_limit_raises_input_error(tags_db):
    db = tags_db
    before = _stored_graph(db)
    original_limit = sys.get_int_max_str_digits()
    limit = sys.int_info.str_digits_check_threshold
    tags_json = "[" + "9" * (limit + 1) + "]"
    try:
        sys.set_int_max_str_digits(limit)
        with pytest.raises(InputError, match="^Flashcard tags must be a list of strings$"):
            db.flashcard_store.add_flashcard({"front": "Prompt", "back": "Answer", "tags_json": tags_json})
    finally:
        sys.set_int_max_str_digits(original_limit)
    assert _stored_graph(db) == before


def test_flashcard_tags_json_recursion_raises_input_error(tags_db, monkeypatch):
    db = tags_db
    card = _card(db, linked=True)
    before = _stored_graph(db)
    tags_json = "[" * 2000 + '"Old"' + "]" * 2000
    loads = json.loads

    def parse_with_depth_limit(value, *args, **kwargs):
        if value == tags_json:
            raise RecursionError("fixture exceeds the parser depth limit")
        return loads(value, *args, **kwargs)

    monkeypatch.setattr(json, "loads", parse_with_depth_limit)
    with pytest.raises(InputError, match="^Flashcard tags must be a list of strings$"):
        db.flashcard_store.update_flashcard(card, {"tags_json": tags_json}, expected_version=2)
    assert _stored_graph(db) == before


@pytest.mark.parametrize("tags_db", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_bulk_card_tag_misses_scan_the_owner_keyword_inventory_once(tags_db, monkeypatch):
    db = tags_db
    restored_id = db.add_keyword("Caf\u00e9")
    assert db.soft_delete_keyword(restored_id, expected_version=1)
    execute = db.backend.execute
    scans = []

    def observe(query, *args, **kwargs):
        sql = " ".join(query.lower().split())
        if sql.startswith("select") and "from chacha_keywords where 1 = 1" in sql and " limit " not in sql:
            scans.append(query)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", observe)
    first, second = db.flashcard_store.add_flashcards_bulk([
        {"front": "First", "back": "Answer", "tags": ["New A", "New B", "CAFE\u0301"]},
        {"front": "Second", "back": "Answer", "tags": ["new b", "caf\u00e9", "New C"]},
    ])
    assert len(scans) == 1
    assert json.loads(db.flashcard_store.get_flashcard(first)["tags_json"]) == ["New A", "New B", "CAFE\u0301"]
    assert json.loads(db.flashcard_store.get_flashcard(second)["tags_json"]) == ["New B", "CAFE\u0301", "New C"]
    assert db.get_keyword_by_id(restored_id)["version"] == 3


def test_merge_updates_only_affected_card_mirrors_and_respects_existing_order(tags_db, monkeypatch):
    db = tags_db
    cards = [_card(db) for _ in range(6)]
    supplied = (["Old", "Keep", "New"], ["Old", "Keep"], ["Old", "Keep"], ["New", "Keep"], ["Old", "Keep"], ["Unrelated"])
    for card, tags in zip(cards, supplied, strict=True):
        assert db.flashcard_store.set_flashcard_tags(card, tags)
    too_deep = "[" * 2000 + '"Old"' + "]" * 2000
    with db.transaction() as conn:
        for card in (cards[3], cards[5]):
            conn.execute("UPDATE flashcards SET tags_json = ? WHERE uuid = ?", ("[stale]", card))
        conn.execute("UPDATE flashcards SET tags_json = ? WHERE uuid = ?", (too_deep, cards[2]))
        conn.execute("UPDATE flashcards SET tags_json = ? WHERE uuid = ?", ('["Keep", "New"]', cards[4]))
    loads = json.loads

    def parse_with_depth_limit(value, *args, **kwargs):
        if value == too_deep:
            raise RecursionError("fixture exceeds the parser depth limit")
        return loads(value, *args, **kwargs)

    monkeypatch.setattr(json, "loads", parse_with_depth_limit)
    before = {row["uuid"]: row for row in _stored_graph(db)[0]}
    source = db.get_keyword_by_text("Old")
    target = db.get_keyword_by_text("New")
    _merge_tags(db)
    stored, links, keywords, changes = _stored_graph(db)
    by_uuid = {row["uuid"]: row for row in stored}
    expected = (["Keep", "New"], ["New", "Keep"], ["Keep", "New"], ["Keep", "New"], ["Keep", "New"])
    for card, names in zip(cards[:-1], expected, strict=True):
        row = by_uuid[card]
        assert json.loads(row["tags_json"]) == names
        assert row["version"] == before[card]["version"] + 1
        assert {link["keyword_id"] for link in links if link["card_id"] == row["id"]} == {
            target["id"], db.get_keyword_by_text("Keep")["id"],
        }
        if isinstance(db.get_connection(), sqlite3.Connection):
            assert any(event["entity"] == "flashcards" and event["entity_id"] == card and event["version"] == row["version"] for event in changes)
    assert by_uuid[cards[-1]] == before[cards[-1]]
    tombstone = next(row for row in keywords if row["id"] == source["id"])
    assert (bool(tombstone["deleted"]), tombstone["version"], tombstone["merged_into_sync_id"]) == (True, 2, target["sync_id"])


@pytest.mark.parametrize("match", ["exact", "unambiguous", "ambiguous"])
def test_merge_preserves_only_trustworthy_order_for_target_with_distinct_legacy_links(tags_db, match):
    db = tags_db
    target_name, alternate_name = "Stra\u00dfe", "STRASSE"
    source_id = db.add_keyword("Old")
    card = _card(db)
    assert db.flashcard_store.set_flashcard_tags(card, ["Zulu", "Alpha", target_name])
    target_id = db.get_keyword_by_text(target_name)["id"]
    expected = ["Zulu", alternate_name, "Alpha", target_name]
    stored = expected.copy()
    if match == "unambiguous":
        stored[0] = "ZULU"
    elif match == "ambiguous":
        stored.append("strasse")
        expected = ["Alpha", target_name, alternate_name, "Zulu"]

    # The legacy database allows both display spellings, but new tag intents resolve them by canonical identity.
    table = db._map_table_for_backend("keywords")
    now = db.ctx.utc_now_iso()
    with db.transaction() as conn:
        alternate_id = conn.execute(
            f"INSERT INTO {table} (sync_id, keyword, created_at, last_modified, client_id) "  # nosec B608
            "VALUES (?, ?, ?, ?, ?) RETURNING id",
            (str(uuid.uuid4()), alternate_name, now, now, db.client_id),
        ).fetchone()["id"]
        card_id = conn.execute("SELECT id FROM flashcards WHERE uuid = ?", (card,)).fetchone()["id"]
        conn.execute(
            "INSERT INTO flashcard_keywords (card_id, keyword_id, created_at) VALUES (?, ?, ?)",
            (card_id, alternate_id, now),
        )
        conn.execute("UPDATE flashcards SET tags_json = ? WHERE id = ?", (json.dumps(stored), card_id))

    before = db.flashcard_store.get_flashcard(card)
    db.merge_keywords(source_keyword_id=source_id, target_keyword_id=target_id, expected_source_version=1)
    with chacha_operation(independent=True):
        after = db.flashcard_store.get_flashcard(card)
        assert {row["id"]: row["keyword"] for row in db.flashcard_store.get_keywords_for_flashcard(card)} == {
            target_id: target_name,
            alternate_id: alternate_name,
            db.get_keyword_by_text("Alpha")["id"]: "Alpha",
            db.get_keyword_by_text("Zulu")["id"]: "Zulu",
        }
    assert json.loads(after["tags_json"]) == expected
    assert after["version"] == before["version"] + (match != "exact")


def test_rename_delete_and_restore_mirror_actual_retained_links(tags_db):
    db = tags_db
    card = _card(db, linked=True)
    old = db.get_keyword_by_text("Old")
    db.rename_keyword(old["id"], "Renamed", old["version"])
    with chacha_operation(independent=True):
        assert json.loads(db.flashcard_store.get_flashcard(card)["tags_json"]) == ["Renamed", "Keep"]
    assert db.soft_delete_keyword(old["id"], 2)
    with chacha_operation(independent=True):
        assert json.loads(db.flashcard_store.get_flashcard(card)["tags_json"]) == ["Keep"]
        assert _tags(db, card) == ["Keep"]
    assert db.add_keyword("Renamed") == old["id"]
    with chacha_operation(independent=True):
        row = db.flashcard_store.get_flashcard(card)
        assert row["version"] == 5
        assert json.loads(row["tags_json"]) == ["Keep", "Renamed"]
        assert _tags(db, card) == ["Keep", "Renamed"]


def test_keyword_soft_delete_normalizes_mirror_driver_error_and_rolls_back(tags_db, monkeypatch):
    db = tags_db
    _card(db, linked=True)
    keyword = db.get_keyword_by_text("Old")
    before = _stored_graph(db)

    def fail_mirror(conn, prior):
        conn.execute("SELECT missing_fixture_column FROM flashcards")

    monkeypatch.setattr(db.flashcard_store, "refresh_flashcard_keyword_mirrors", fail_mirror)
    with pytest.raises(CharactersRAGDBError, match="Failed to delete keyword"):
        db.soft_delete_keyword(keyword["id"], keyword["version"])

    assert _stored_graph(db) == before


@pytest.mark.parametrize("tags_db", ["sqlite"], indirect=True)
def test_keyword_rename_normalizes_sqlite_mirror_driver_error_and_rolls_back(tags_db, monkeypatch):
    db = tags_db
    _card(db, linked=True)
    keyword = db.get_keyword_by_text("Old")
    before = _stored_graph(db)

    def fail_mirror(conn, prior):
        row = conn.execute("SELECT keyword FROM keywords WHERE id = ?", (keyword["id"],)).fetchone()
        assert row["keyword"] == "Renamed"
        conn.execute("SELECT missing_fixture_column FROM flashcards")

    monkeypatch.setattr(db.flashcard_store, "refresh_flashcard_keyword_mirrors", fail_mirror)
    with pytest.raises(CharactersRAGDBError, match="^Failed to rename keyword$"):
        db.rename_keyword(keyword["id"], "Renamed", keyword["version"])

    assert _stored_graph(db) == before


@pytest.mark.parametrize("tags_db", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("operation", ["patch", "delete", "reset"])
def test_stale_card_write_conflicts_after_concurrent_keyword_rename(tags_db, monkeypatch, operation):
    db = tags_db
    card = _card(db, linked=True)
    before = db.flashcard_store.get_flashcard(card)
    keyword = db.get_keyword_by_text("Old")
    execute = db.backend.execute
    renamed = False

    def rename_before_update(query, *args, **kwargs):
        nonlocal renamed
        # Complete the competing commit before this connection acquires the card row.
        sql = " ".join(query.upper().split())
        if not renamed and "FROM FLASHCARDS WHERE UUID" in sql and sql.endswith("FOR UPDATE"):
            renamed = True
            with chacha_operation(independent=True):
                db.rename_keyword(keyword["id"], "Renamed", keyword["version"])
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", rename_before_update)
    with pytest.raises(ConflictError, match="Version mismatch"):
        if operation == "patch":
            db.flashcard_store.update_flashcard(card, {"front": "Stale"}, expected_version=before["version"])
        elif operation == "delete":
            db.flashcard_store.soft_delete_flashcard(card, expected_version=before["version"])
        else:
            db.flashcard_store.reset_flashcard_scheduling(card, expected_version=before["version"])

    assert renamed
    after = db.flashcard_store.get_flashcard(card)
    assert after["front"] == before["front"]
    assert after["version"] == before["version"] + 1
    assert json.loads(after["tags_json"]) == ["Renamed", "Keep"]


@pytest.mark.parametrize("tags_db", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_stale_card_write_accepts_concurrent_soft_delete_as_idempotent(tags_db, monkeypatch):
    db = tags_db
    card = _card(db)
    execute = db.backend.execute
    deleted = False

    def delete_before_update(query, *args, **kwargs):
        nonlocal deleted
        # Complete the competing commit before this connection acquires the card row.
        sql = " ".join(query.upper().split())
        if not deleted and "FROM FLASHCARDS WHERE UUID" in sql and sql.endswith("FOR UPDATE"):
            deleted = True
            with chacha_operation(independent=True):
                assert db.flashcard_store.soft_delete_flashcard(card, expected_version=1)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", delete_before_update)
    assert db.flashcard_store.soft_delete_flashcard(card, expected_version=1)
    assert deleted
    assert db.flashcard_store.soft_delete_flashcard(card, expected_version=1)
    row = next(row for row in _stored_graph(db)[0] if row["uuid"] == card)
    assert (bool(row["deleted"]), row["version"]) == (True, 2)


def test_unadmitted_flashcard_rejection_does_not_settle_pending_work(tags_db):
    db = tags_db
    card = _card(db, linked=True)
    with db.transaction():
        assert db.flashcard_store.update_flashcard(card, {"front": "Pending"}, expected_version=2)
        with pytest.raises(InputError, match="fresh"):
            db.flashcard_store.set_flashcard_tags(card, ["Rejected"])
        assert db.flashcard_store.get_flashcard(card)["front"] == "Pending"
    assert _tags(db, card) == ["Keep", "Old"]
    assert db.get_keyword_by_text("Rejected") is None


@pytest.mark.parametrize("fault", ["mirror", "native_commit", "swallowed_false", "short_success"])
def test_keyword_publication_faults_do_not_persist_card_or_graph_changes(tags_db, monkeypatch, fault):
    db = tags_db
    card = _card(db, linked=True)
    db.add_keyword("New")
    before = _stored_graph(db)
    if fault == "mirror":
        def fail_mirror(*args, **kwargs):
            raise CharactersRAGDBError("injected mirror failure")

        monkeypatch.setattr(db.flashcard_store, "refresh_flashcard_keyword_mirrors", fail_mirror, raising=False)
        with pytest.raises(CharactersRAGDBError, match="injected mirror failure"):
            _merge_tags(db)
    elif fault == "native_commit":
        db.get_connection()
        raw = db._connection_state().conn
        attempted = []
        if isinstance(raw, sqlite3.Connection):
            def deny_commit(action, operation, arg, database, trigger):
                if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                    attempted.append(operation)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            raw.set_authorizer(deny_commit)
        else:
            from psycopg import Connection, OperationalError

            commit = Connection.commit

            def fail_commit(conn):
                if conn is raw:
                    attempted.append("COMMIT")
                    raise OperationalError("injected driver commit failure")
                return commit(conn)

            monkeypatch.setattr(Connection, "commit", fail_commit)
        # The setter is the writer under test, not a mock of the publication manager.
        with pytest.raises(CharactersRAGDBError, match="^Keyword publication was rolled back$"):
            db.flashcard_store.set_flashcard_tags(card, ["New"])
        assert attempted == ["COMMIT"]
    elif fault == "swallowed_false":
        sync = db.flashcard_store._sync_flashcard_keyword_links

        def write_then_false(*args, **kwargs):
            sync(*args, **kwargs)
            return False

        monkeypatch.setattr(db.flashcard_store, "_sync_flashcard_keyword_links", write_then_false)
        with pytest.raises(CharactersRAGDBError, match="rolled back"):
            with db._keyword_publication():
                with pytest.raises(CharactersRAGDBError, match="keyword links"):
                    db.flashcard_store.set_flashcard_tags(card, ["New"])
    else:
        sync = db.flashcard_store._sync_flashcard_keyword_links

        def remove_old_links_only(conn, card_id, desired):
            return sync(conn, card_id, [])

        monkeypatch.setattr(db.flashcard_store, "_sync_flashcard_keyword_links", remove_old_links_only)
        with pytest.raises(CharactersRAGDBError, match="keyword links"):
            db.flashcard_store.set_flashcard_tags(card, ["New"])
    assert _stored_graph(db) == before
