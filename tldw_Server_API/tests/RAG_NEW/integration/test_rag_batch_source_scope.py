"""POST /rag/batch searches only the sources the request names (TASK-17976).

Real SQLite media, notes and collections stores sit behind the route. Every store also holds a
document that matches the query and is not named, so a dropped scope shows up as an extra result.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps, DB_Deps, Prompts_DB_Deps, billing_deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit, get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import rag_unified as rag_ep
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management import notes_purge_cleanup, notes_purge_exports
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.RAG.rag_service import checkpoint as cp_mod
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

pytestmark = pytest.mark.integration

QUERIES = ["Rowan observatory", "Rowan station"]
NOTE_NAMED = "11111111-1111-4111-8111-111111111111"
NOTE_OTHER = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def library(media_database, tmp_path, monkeypatch):
    """A client for user 1, whose library holds two matching media items and two matching notes."""
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setattr(cp_mod.CheckpointManager, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    # The owner's notes have had a permanent deletion; tests change the epoch to add another.
    monkeypatch.setattr(notes_purge_exports, "require_owner_notes_reads", lambda _owner: True)
    monkeypatch.setattr(notes_purge_cleanup, "_product_for", lambda _owner: None)
    monkeypatch.setattr(notes_purge_exports, "epoch", lambda _product: "first")

    media_ids = [
        media_database.add_media_with_keywords(
            title=f"Rowan {label}",
            content=f"Rowan observatory station, {label} record.",
            media_type="document",
            keywords=["rowan"],
            owner_user_id=1,
        )[0]
        for label in ("named", "other")
    ]
    notes = CharactersRAGDB(str(tmp_path / "chacha.db"), client_id="1")
    for note_id, label in ((NOTE_NAMED, "named"), (NOTE_OTHER, "other")):
        notes.add_note(f"Rowan {label}", f"Rowan observatory station, {label} note.", note_id=note_id)
    collections = CollectionsDatabase.from_backend(1, media_database.backend)

    app = FastAPI()
    app.include_router(rag_ep.router)
    app.dependency_overrides.update(
        {
            get_request_user: lambda: User(id=1, username="owner", email=None, is_active=True),
            get_auth_principal: lambda: AuthPrincipal(kind="user", user_id=1, permissions=["media.read"]),
            check_rate_limit: lambda: None,
            rag_ep.get_media_db_for_user: lambda: media_database,
            rag_ep.get_chacha_db_for_user: lambda: notes,
            rag_ep.get_prompts_db_for_user: lambda: None,
            rag_ep.get_collections_db_for_user: lambda: collections,
        }
    )
    # A resumed batch opens its owner's stores itself.
    monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda _owner: nullcontext(media_database))

    async def owner_notes(_owner):
        return notes

    async def owner_prompts(*_args):
        return None

    monkeypatch.setattr(ChaCha_Notes_DB_Deps, "get_chacha_db_for_owner", owner_notes)
    monkeypatch.setattr(Prompts_DB_Deps, "get_prompts_db_for_user", owner_prompts)

    with TestClient(app) as client:
        yield SimpleNamespace(client=client, media=media_ids, collections=collections, media_db=media_database)
    notes.close_connection()


def _post(library, **scope):
    body = {
        "queries": QUERIES,
        "sources": ["media_db", "notes"],
        "search_mode": "fts",
        "enable_reranking": False,
        "enable_cache": False,
        **scope,
    }
    return library.client.post("/api/v1/rag/batch", json=body)


def _found(response):
    """The media and note IDs each query returned."""
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["failed"] == 0, body
    return [{str(doc["id"]).removeprefix("note_") for doc in result["documents"]} for result in body["results"]]


def _collection(library, *items, user_id=1):
    """A media collection holding ``(media_id, status)`` items."""
    db = CollectionsDatabase.from_backend(user_id, library.media_db.backend)
    collection = db.create_media_collection(name="Rowan talks", kind="conference")
    _add_items(db, collection.id, *items)
    return collection.id


def _add_items(db, collection_id, *items):
    for media_id, status in items:
        db.add_media_collection_item(
            collection_id=collection_id,
            source_url=f"https://example.com/{media_id}",
            status=status,
            media_id=media_id,
        )


def _resume(library, checkpoint_id):
    """Resume the batch as if it had stopped before its first query finished."""
    manager = cp_mod.CheckpointManager()
    done = manager.load_by_id(checkpoint_id)
    stopped = manager.create("rag_batch", total_items=len(QUERIES), config=done.config, metadata=done.metadata)
    return library.client.post(f"/api/v1/rag/batch/resume/{stopped.checkpoint_id}")


@pytest.mark.parametrize("scope", [{}, {"include_media_ids": [], "include_note_ids": []}])
def test_a_batch_naming_no_sources_searches_the_whole_library(library, scope):
    everything = {*map(str, library.media), NOTE_NAMED, NOTE_OTHER}
    assert _found(_post(library, **scope)) == [everything] * 2


@pytest.mark.parametrize("notes", [{}, {"include_note_ids": []}])
def test_named_media_ids_limit_every_query(library, notes):
    found = _found(_post(library, include_media_ids=[library.media[0]], **notes))
    assert found == [{str(library.media[0])}] * 2


@pytest.mark.parametrize("media", [{}, {"include_media_ids": []}])
def test_named_note_ids_limit_every_query(library, media):
    assert _found(_post(library, include_note_ids=[NOTE_NAMED], **media)) == [{NOTE_NAMED}] * 2


def test_named_media_and_notes_are_searched_together(library):
    found = _found(_post(library, include_media_ids=[library.media[0]], include_note_ids=[NOTE_NAMED]))
    assert found == [{str(library.media[0]), NOTE_NAMED}] * 2


def test_a_collection_limits_every_query_to_its_ready_media(library):
    named, other = library.media
    collection_id = _collection(library, (named, "completed"), (other, "failed"))
    assert _found(_post(library, collection_id=collection_id)) == [{str(named)}] * 2


def test_a_collection_with_nothing_ready_finds_nothing(library):
    collection_id = _collection(library, (library.media[0], "failed"))
    assert _found(_post(library, collection_id=collection_id)) == [set()] * 2


def test_media_ids_outside_the_collection_are_not_searched(library):
    named, other = library.media
    collection_id = _collection(library, (named, "completed"))
    assert _found(_post(library, collection_id=collection_id, include_media_ids=[other])) == [set()] * 2


def test_a_default_batch_searches_as_the_signed_in_user_within_its_scope(library, monkeypatch):
    """The vector store is chosen by user id, so a body naming someone else must not reach it."""
    seen = {}

    async def record(**kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(up, "unified_batch_pipeline", record)
    body = {"queries": QUERIES, "user_id": "73", "include_media_ids": [1], "include_note_ids": [NOTE_NAMED]}

    assert library.client.post("/api/v1/rag/batch", json=body).status_code == 200
    assert (seen["search_mode"], seen["include_media_ids"], seen["include_note_ids"]) == ("hybrid", [1], [NOTE_NAMED])
    assert seen["user_id"] == "1"
    assert seen["retrieval_plan"].collection_names["media_db"] == "user_1_media_embeddings"


def test_another_users_collection_is_refused_before_any_query_runs(library, monkeypatch):
    ran = []

    async def record(queries, **_kwargs):
        ran.extend(queries)
        return []

    def admit(*_args):
        async def check(response, **_kwargs):
            response.headers["X-Billing-Limit"] = "10"

        return check

    monkeypatch.setattr(up, "unified_batch_pipeline", record)
    monkeypatch.setattr(billing_deps, "require_within_limit", admit)
    collection_id = _collection(library, (library.media[0], "completed"), user_id=2)

    response = _post(library, collection_id=collection_id)

    assert (response.status_code, response.json()["detail"]) == (404, "media_collection_not_found")
    assert response.headers["X-Billing-Limit"] == "10"
    assert ran == []


def test_a_resumed_batch_keeps_its_collection_scope(library):
    named, other = library.media
    collection_id = _collection(library, (named, "completed"))
    checkpoint_id = _post(library, collection_id=collection_id, enable_checkpoint=True).json()["checkpoint_id"]
    _add_items(library.collections, collection_id, (other, "completed"))
    assert _found(_resume(library, checkpoint_id)) == [{str(named)}] * 2


def test_a_resumed_batch_of_named_notes_stops_after_a_permanent_deletion(library, monkeypatch):
    """Naming a note searches Notes even when ``sources`` leaves it out."""
    response = _post(library, sources=["media_db"], include_note_ids=[NOTE_NAMED], enable_checkpoint=True)
    assert _found(response) == [{NOTE_NAMED}] * 2
    checkpoint_id = response.json()["checkpoint_id"]
    assert _found(_resume(library, checkpoint_id)) == [{NOTE_NAMED}] * 2

    monkeypatch.setattr(notes_purge_exports, "epoch", lambda _product: "second")
    assert _resume(library, checkpoint_id).status_code == 409
