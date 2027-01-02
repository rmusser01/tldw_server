"""Flashcard image content works with SQLite rows and PostgreSQL mappings."""

import hashlib
import io
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tldw_Server_API.app.api.v1.endpoints import flashcards
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.chacha.flashcard_store import FlashcardStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendType, CharactersRAGDB


def _build_png_bytes():
    buffer = io.BytesIO()
    Image.new("RGBA", (1, 1), (255, 0, 0, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = _build_png_bytes()


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def asset_db(request, tmp_path):
    """Use the official per-test PostgreSQL fixture and a real SQLite control."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "asset-content.db", client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _client(db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router, prefix="/api/v1")
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


def _save_asset(db):
    return db.flashcard_store.add_flashcard_asset(
        image_bytes=PNG_BYTES,
        mime_type="image/png",
        original_filename="pixel.png",
        width=1,
        height=1,
    )


@pytest.mark.integration
def test_populated_asset_content_round_trips_exact_bytes(asset_db):
    asset_uuid = _save_asset(asset_db)
    metadata = asset_db.flashcard_store.get_flashcard_asset(asset_uuid)
    assert metadata["uuid"] == asset_uuid
    assert metadata["byte_size"] == len(PNG_BYTES)
    assert metadata["sha256"] == hashlib.sha256(PNG_BYTES).hexdigest()
    assert asset_db.flashcard_store.get_flashcard_asset_content(asset_uuid) == PNG_BYTES


@pytest.mark.integration
def test_actual_upload_and_repeated_content_http_requests_return_image(asset_db):
    with _client(asset_db) as client:
        uploaded = client.post("/api/v1/flashcards/assets", files={"file": ("pixel.png", PNG_BYTES, "image/png")})
        assert uploaded.status_code == 200, uploaded.text
        metadata = uploaded.json()
        assert metadata["byte_size"] == len(PNG_BYTES)
        assert (metadata["width"], metadata["height"]) == (1, 1)
        assert metadata["reference"] == f"flashcard-asset://{metadata['asset_uuid']}"
        for _ in range(2):
            content = client.get(f"/api/v1/flashcards/assets/{metadata['asset_uuid']}/content")
            assert content.status_code == 200, content.text
            assert content.headers["content-type"] == "image/png"
            assert content.content == PNG_BYTES


@pytest.mark.integration
@pytest.mark.parametrize("state", ["missing", "deleted"])
def test_unavailable_asset_returns_none_and_actual_http_404(asset_db, state):
    asset_uuid = str(uuid.uuid4())
    if state == "deleted":
        asset_uuid = _save_asset(asset_db)
        with asset_db.transaction() as conn:
            conn.execute("UPDATE flashcard_assets SET deleted = ? WHERE uuid = ?", (True, asset_uuid))
    assert asset_db.flashcard_store.get_flashcard_asset_content(asset_uuid) is None
    with _client(asset_db) as client:
        content = client.get(f"/api/v1/flashcards/assets/{asset_uuid}/content")
        assert content.status_code == 404, content.text
        assert content.json() == {"detail": "Flashcard asset not found"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "blob", [PNG_BYTES, memoryview(PNG_BYTES), b"", None], ids=["bytes", "memoryview", "empty", "null"]
)
def test_named_binary_row_preserves_conversion_and_defensive_null(monkeypatch, blob):
    """NULL is defensive only: both real database schemas require image_data."""
    db = object.__new__(CharactersRAGDB)
    db.flashcard_store = FlashcardStore(db.ctx)
    db.client_id = "row-owner"
    monkeypatch.setattr(CharactersRAGDB, "backend_type", property(lambda _self: BackendType.POSTGRESQL))
    monkeypatch.setattr(
        db, "execute_query", lambda *_args, **_kwargs: SimpleNamespace(fetchone=lambda: {"image_data": blob})
    )
    result = db.flashcard_store.get_flashcard_asset_content("row-boundary-control")
    assert result == (None if blob is None else bytes(blob))
    assert result is None or isinstance(result, bytes)


@pytest.mark.parametrize("bulk", [False, True], ids=["single", "bulk"])
def test_text_edits_reconcile_the_last_shared_reference(asset_db, bulk):
    store = asset_db.flashcard_store
    asset = _save_asset(asset_db)
    ref = f"![slide](flashcard-asset://{asset})"
    endpoint = "/api/v1/flashcards"
    with _client(asset_db) as client:
        response = client.post(endpoint, json={"front": "Question", "back": ref, "notes": ref})
        assert response.status_code == 200, response.text
        card = response.json()
        version = store.get_flashcard_asset(asset)["version"]

        def patch(**updates):
            data = {"expected_version": card["version"], **updates}
            if bulk:
                response = client.patch(endpoint + "/bulk", json=[{"uuid": card["uuid"], **data}])
                assert response.status_code == 200, response.text
                result = response.json()["results"][0]
                assert result["status"] == "updated", result
                return result["flashcard"]
            response = client.patch(endpoint + "/" + card["uuid"], json=data)
            assert response.status_code == 200, response.text
            return response.json()

        card = patch(tags=["review"])
        card = patch(notes="")
        retained = store.get_flashcard_asset(asset)
        assert (retained["card_uuid"], retained["version"]) == (card["uuid"], version)
        card = patch(back="Answer")
        detached = store.get_flashcard_asset(asset)
        assert (detached["card_uuid"], detached["version"]) == (None, version + 1)
        other = client.post(endpoint, json={"front": ref, "back": "Another answer"})
        assert other.status_code == 200, other.text
        assert store.get_flashcard_asset(asset)["card_uuid"] == other.json()["uuid"]


def test_duplicate_claim_in_bulk_creates_no_cards_or_ownership(asset_db):
    asset = _save_asset(asset_db)
    ref = f"![slide](flashcard-asset://{asset})"
    store = asset_db.flashcard_store
    start = store.count_flashcards()
    with _client(asset_db) as client:
        response = client.post(
            "/api/v1/flashcards/bulk",
            json=[
                {"front": "free", "back": "answer"},
                {"front": ref, "back": "first"},
                {"front": "second", "back": ref},
            ],
        )
    assert response.status_code in (400, 409), response.text
    assert store.count_flashcards() == start
    assert store.get_flashcard_asset(asset)["card_uuid"] is None


@pytest.mark.unit
def test_postgres_lost_claim_uses_owner_and_card_guards_then_rolls_back(monkeypatch):
    """Drive the PostgreSQL branch through its real statement translation without a server."""
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    db = object.__new__(CharactersRAGDB)
    db.client_id = "owner"
    monkeypatch.setattr(CharactersRAGDB, "backend_type", property(lambda _: BackendType.POSTGRESQL))
    executed = []
    calls = []
    responses = iter(
        [
            SimpleNamespace(),  # savepoint in the caller's transaction
            SimpleNamespace(fetchone=lambda: {"id": 1}),  # owned card
            SimpleNamespace(fetchall=lambda: []),  # previous attachments
            SimpleNamespace(rowcount=0),  # competing writer claimed it
            SimpleNamespace(fetchone=lambda: {"card_id": 2}),
            SimpleNamespace(),  # rollback to the savepoint
            SimpleNamespace(),  # release it
        ]
    )

    def execute(*args):
        calls.append(args)
        return next(responses)

    conn = SimpleNamespace(execute=execute)

    @contextmanager
    def transaction(*, preserve_existing):
        assert preserve_existing
        try:
            yield conn
        except ConflictError:
            executed.append("rollback")
            raise
        executed.append("commit")

    monkeypatch.setattr(db, "transaction", transaction)
    monkeypatch.setattr(db, "_connection_state", lambda: None)
    store = FlashcardStore(db.ctx)
    with pytest.raises(ConflictError):
        store.reconcile_flashcard_asset_refs("card", front="![x](flashcard-asset://asset)", back="", extra="", notes="")
    assert [args[0] for args in calls if len(args) == 1] == [
        "SAVEPOINT flashcard_write",
        "ROLLBACK TO SAVEPOINT flashcard_write",
        "RELEASE SAVEPOINT flashcard_write",
    ]
    statements = [db._prepare_backend_statement(*args) for args in calls if len(args) == 2]
    for sql, params in statements:
        assert "client_id = %s" in sql
        assert params[-1] == "owner"
    assert statements[0][0].endswith("FOR UPDATE")
    assert "card_id IS NULL" in statements[2][0]
    assert executed == ["rollback"]


def test_concurrent_card_creates_leave_a_single_owner(asset_db):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
    from tldw_Server_API.app.core.Flashcards.asset_refs import build_flashcard_asset_markdown

    store = asset_db.flashcard_store
    asset = store.add_flashcard_asset(image_bytes=b"scan", mime_type="image/png", original_filename="a.png")
    ready = Barrier(2)

    def create(name):
        try:
            ready.wait(timeout=5)
            return store.add_flashcard({"front": name, "back": build_flashcard_asset_markdown(asset, "claim")})
        except ConflictError:
            return None
        finally:
            asset_db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        winners = [card for card in workers.map(create, ["first", "second"]) if card]
    assert winners == [store.get_flashcard_asset(asset)["card_uuid"]]
    assert store.count_flashcards() == 1
