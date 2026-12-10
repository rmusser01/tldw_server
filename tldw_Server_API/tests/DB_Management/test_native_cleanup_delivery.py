"""Hard purge commits the conversation graph and candidate work together."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.tests.DB_Management.test_native_asset_context_read import reference_case
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import native_fork_db as native_fork_db
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_concurrency import (
    _assert_pg_blocker,
    _warm_worker,
)

pytestmark = pytest.mark.integration


def graph(db, chat_id, claim_id):
    with db.transaction() as conn:
        conversation = conn.execute("SELECT * FROM conversations WHERE id = ?", (chat_id,)).fetchone()
        claim = conn.execute(
            "SELECT * FROM native_chat_asset_claims WHERE claim_id = ?", (claim_id,),
        ).fetchone()
        references = conn.execute(
            "SELECT * FROM native_chat_asset_references WHERE conversation_id = ? ORDER BY reference_id", (chat_id,),
        ).fetchall()
        work = conn.execute(
            "SELECT * FROM native_chat_cleanup_work WHERE candidate_id = ?", (claim["candidate_id"],),
        ).fetchall()
    return (
        dict(conversation) if conversation else None, dict(claim),
        tuple(map(dict, references)), tuple(map(dict, work)),
    )


async def delete_chat_over_http(db, chat_id, *, expected_version=None):
    app = FastAPI()
    app.include_router(character_chat_sessions.router, prefix="/api/v1/chats")
    app.dependency_overrides[character_chat_sessions.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[character_chat_sessions.get_chacha_db_for_user] = lambda: db
    params = {"hard_delete": "true", "scope_type": "global"}
    if expected_version is not None:
        params["expected_version"] = expected_version
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.delete(f"/api/v1/chats/{chat_id}", params=params)


@pytest.mark.parametrize("change", ["replace", "restore", "retrash"])
async def test_hard_delete_http_checks_the_verified_chat_under_lock(native_fork_db, tmp_path, monkeypatch, change):
    db = native_fork_db
    _, chat_id, claim, _ = await reference_case(db, tmp_path, monkeypatch)
    assert db.soft_delete_conversation(chat_id, 1)
    original, _, _, _ = graph(db, chat_id, claim["claim_id"])

    def sync_lookup(*_args):
        if change == "replace":
            assert db.hard_delete_conversation(chat_id)
            assert db.add_conversation({"id": chat_id, "title": "Replacement"}) == chat_id
            assert db.soft_delete_conversation(chat_id, 1)
        else:
            assert db.restore_conversation(chat_id, original["version"])
            if change == "retrash":
                assert db.soft_delete_conversation(chat_id, original["version"] + 1)
        return None

    monkeypatch.setattr(character_chat_sessions, "_active_chat_sync_service", sync_lookup)
    response = await delete_chat_over_http(db, chat_id, expected_version=None if change == "restore" else 2)

    assert response.status_code == 409, response.text
    current, retained, references, pending = graph(db, chat_id, claim["claim_id"])
    if change == "replace":
        assert current["title"] == "Replacement"
        assert current["source_incarnation_id"] != original["source_incarnation_id"]
        assert current["version"] == original["version"] and current["deleted"]
    else:
        assert current["source_incarnation_id"] == original["source_incarnation_id"]
        assert bool(current["deleted"]) is (change == "retrash")
        assert (retained["state"], len(references), pending) == ("live", 2, ())


async def test_hard_delete_refuses_an_old_trash_selection_before_request(native_fork_db, monkeypatch):
    db = native_fork_db
    chat_id = db.add_conversation({"title": "Original"})
    assert db.soft_delete_conversation(chat_id, 1)

    app = FastAPI()
    app.include_router(character_chat_sessions.router, prefix="/api/v1/chats")
    app.dependency_overrides[character_chat_sessions.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[character_chat_sessions.get_chacha_db_for_user] = lambda: db
    monkeypatch.setattr(character_chat_sessions, "_active_chat_sync_service", lambda *_args: None)
    list_params = {"deleted_only": True, "include_message_counts": False}
    delete_path = f"/api/v1/chats/{chat_id}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/chats/", params=list_params)
        assert response.status_code == 200, response.text
        original, = response.json()["chats"]
        original_incarnation = db.get_conversation_by_id(chat_id, include_deleted=True)["source_incarnation_id"]
        params = {"hard_delete": True, "expected_version": original["version"]}
        legacy_delete = await client.delete(delete_path, params=params)
        assert legacy_delete.status_code == 204, legacy_delete.text

        assert db.add_conversation({"id": chat_id, "title": "Replacement"}) == chat_id
        assert db.soft_delete_conversation(chat_id, 1)
        response = await client.get("/api/v1/chats/", params=list_params)
        assert response.status_code == 200, response.text
        replacement, = response.json()["chats"]
        assert replacement["id"] == original["id"] and replacement["version"] == original["version"]

        stale_delete = await client.delete(
            delete_path, params={**params, "expected_incarnation_id": original_incarnation},
        )
        assert stale_delete.status_code == 409, stale_delete.text
        assert original["source_incarnation_id"] == original_incarnation
        assert replacement["source_incarnation_id"] != original_incarnation
        assert db.get_conversation_by_id(chat_id, include_deleted=True)["title"] == "Replacement"
        fresh_delete = await client.delete(
            delete_path, params={**params, "expected_incarnation_id": replacement["source_incarnation_id"]},
        )
        assert fresh_delete.status_code == 204, fresh_delete.text


async def test_hard_delete_http_refuses_same_version_sync_retrash(native_fork_db, monkeypatch):
    db = native_fork_db
    chat_id = db.add_conversation({"title": "Original trash selection"})
    assert db.soft_delete_conversation(chat_id, 1)
    original = db.get_conversation_by_id(chat_id, include_deleted=True)

    def sync_lookup(*_args):
        # Both accepted projection writes use the same revision as the original Trash row.
        sync = dict(
            conversation_id=chat_id, sync_client_id="1",
            object_revision=original["version"], object_hash="unused",
        )
        assert db.upsert_conversation_from_sync(title="Restored via Sync", **sync)
        assert db.tombstone_conversation_from_sync(**sync)
        return None

    monkeypatch.setattr(character_chat_sessions, "_active_chat_sync_service", sync_lookup)
    response = await delete_chat_over_http(db, chat_id, expected_version=original["version"])

    assert response.status_code == 409, response.text
    current = db.get_conversation_by_id(chat_id, include_deleted=True)
    assert current["deleted"] and current["scope_epoch"] == original["scope_epoch"] + 2
    assert (current["source_incarnation_id"], current["version"]) == (
        original["source_incarnation_id"], original["version"],
    )
    monkeypatch.setattr(character_chat_sessions, "_active_chat_sync_service", lambda *_args: None)
    assert (await delete_chat_over_http(db, chat_id, expected_version=current["version"])).status_code == 204


def test_direct_purge_refuses_same_version_sync_scope_round_trip(native_fork_db, monkeypatch):
    db = native_fork_db
    db.workspace_store.upsert_workspace("destination", "Destination")
    chat_id = db.add_conversation({"title": "Original global chat"})
    original = db.get_conversation_by_id(chat_id)
    savepoint = db.savepoint_transaction

    def scope_round_trip_before_lock():
        monkeypatch.setattr(db, "savepoint_transaction", savepoint)
        sync = dict(
            conversation_id=chat_id, title="Updated via Sync", sync_client_id="1",
            object_revision=original["version"], object_hash="unused",
        )
        assert db.upsert_conversation_from_sync(scope_type="workspace", workspace_id="destination", **sync)
        assert db.upsert_conversation_from_sync(scope_type="global", workspace_id=None, **sync)
        return savepoint()

    monkeypatch.setattr(db, "savepoint_transaction", scope_round_trip_before_lock)
    with pytest.raises(ConflictError, match="native_purge_target_changed"):
        db.hard_delete_conversation(chat_id)

    current = db.get_conversation_by_id(chat_id)
    assert current["scope_epoch"] == original["scope_epoch"] + 2
    assert (current["scope_type"], current["workspace_id"]) == ("global", None)
    assert (current["source_incarnation_id"], current["version"]) == (
        original["source_incarnation_id"], original["version"],
    )
    assert db.hard_delete_conversation(chat_id)


@pytest.mark.parametrize("route", ["store", "api"])
async def test_hard_purge_persists_one_discoverable_work_item(native_fork_db, tmp_path, monkeypatch, route):
    db = native_fork_db
    _, chat_id, claim, payload = await reference_case(db, tmp_path, monkeypatch)
    with db.transaction():
        message_id = db.add_message({"conversation_id": chat_id, "sender": "user", "content": "archived observatory"})
        assert chat_id in {row["id"] for row in db.search_conversations_by_title("Private preparing child")}
        assert message_id in {row["id"] for row in db.search_messages_by_content("observatory")}
    if route == "api":
        assert db.soft_delete_conversation(chat_id, 1)
        trashed, live_claim, references, work = graph(db, chat_id, claim["claim_id"])
        assert trashed["deleted"] and live_claim["state"] == "live" and len(references) == 2 and work == ()
        monkeypatch.setattr(character_chat_sessions, "_active_chat_sync_service", lambda *_args: None)
        response = await delete_chat_over_http(db, chat_id)
        assert response.status_code == 204
    else:
        assert db.hard_delete_conversation(chat_id)

    db.close_connection()
    chat, released, references, pending = graph(db, chat_id, claim["claim_id"])
    assert (chat, released["state"], references) == (None, "released", ())
    row, = pending
    assert (row["kind"], row["phase"], row["state"], row["closed_epoch"]) == (
        "candidate_generation", "settle_assets", "pending", None,
    )
    with db.transaction() as conn:
        candidate = conn.execute(
            "SELECT attempt_generation, storage_key FROM native_chat_asset_candidates WHERE candidate_id = ?",
            (claim["candidate_id"],),
        ).fetchone()
        assert db.search_conversations_by_title("Private preparing child") == []
        assert db.search_messages_by_content("observatory") == []
        assert conn.execute("SELECT 1 FROM messages WHERE id = ?", (message_id,)).fetchone() is None
        due, = db.native_erasure.list_due_work(after_work_id="", limit=10, now=datetime.now(timezone.utc), conn=conn)
        assert due.attempt_generation == candidate["attempt_generation"]
        assert db.native_erasure.get_work(due.work_id, conn=conn) == due
        assert db.native_erasure.ensure_candidate_work(due.candidate_id, due.attempt_generation, conn=conn) == due
        assert db.native_erasure.list_due_work(
            after_work_id=due.work_id, limit=10, now=datetime.now(timezone.utc), conn=conn,
        ) == ()
    assert (tmp_path / "user" / "chat_assets" / candidate["storage_key"]).read_bytes() == payload
    assert not db.hard_delete_conversation(chat_id)
    assert graph(db, chat_id, claim["claim_id"])[3] == pending


async def test_candidate_work_failure_rolls_back_the_graph(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    _, chat_id, claim, _ = await reference_case(db, tmp_path, monkeypatch)
    before = graph(db, chat_id, claim["claim_id"])
    store = db.native_erasure
    ensure = getattr(store, "ensure_candidate_work", None)

    def reject_after_recording(candidate_id, attempt_generation, *, conn):
        assert ensure(candidate_id, attempt_generation, conn=conn).state == "pending"
        raise RuntimeError("candidate delivery interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(store, "ensure_candidate_work", reject_after_recording, raising=False)
        with pytest.raises(RuntimeError, match="candidate delivery interrupted"):
            db.hard_delete_conversation(chat_id)

    assert graph(db, chat_id, claim["claim_id"]) == before
    assert db.hard_delete_conversation(chat_id)
    assert graph(db, chat_id, claim["claim_id"])[1]["state"] == "released"


@pytest.mark.parametrize("owner_already_admitted", [False, True])
@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_deployed_legacy_adopted_asset_keeps_blocked_cleanup(
    tmp_path, monkeypatch, request, owner_already_admitted, engine,
):
    """A migrated claim can lose its chat without gaining physical authority."""
    db_path = tmp_path / "legacy-purge.sqlite"
    postgres = engine == "postgres"
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config")) if postgres else None
    with monkeypatch.context() as predecessor:
        if postgres:
            predecessor.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 95)
        else:
            predecessor.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 89)
        db = CharactersRAGDB(db_path, "1", backend=backend)
        try:
            chat_id = db.add_conversation({"title": "Historical owned chat"})
            with db.transaction() as conn:
                conn.execute(
                    "INSERT INTO native_chat_operations "
                    "(client_id, operation_kind, operation_id, owner_key, scope_type, request_digest, "
                    "projection_version, state, child_conversation_id, created_at, updated_at) "
                    "VALUES ('1', 'native_fork_v1', 'old', 'native:1', 'global', 'digest', 'native-fork-v1', "
                    "'committed', ?, '2026-01-01', '2026-01-01')",
                    (chat_id,),
                )
                conn.execute(
                    "INSERT INTO native_chat_asset_candidates "
                    "(client_id, candidate_id, operation_kind, operation_id, owner_key, attempt_generation, "
                    "storage_namespace_id, upload_id, expected_hash, expected_size_bytes, mime_type, "
                    "representation, state, created_at, updated_at) "
                    "VALUES ('1', 'historical-candidate', 'native_fork_v1', 'old', 'native:1', 1, "
                    "'historical-namespace', 'old-upload', 'old-hash', 1, 'text/plain', 'file_v1', "
                    "'adopted', '2026-01-01', '2026-01-01')",
                )
                conn.execute(
                    "INSERT INTO native_chat_asset_claims "
                    "(client_id, claim_id, owner_key, conversation_id, candidate_id, asset_id, asset_revision, "
                    "content_hash, size_bytes, mime_type, representation, state, created_at, updated_at) "
                    "VALUES ('1', 'historical-claim', 'native:1', ?, 'historical-candidate', 'old-asset', 1, "
                    "'old-hash', 1, 'text/plain', 'file_v1', 'live', '2026-01-01', '2026-01-01')",
                    (chat_id,),
                )
        finally:
            db.close_connection()

    db = CharactersRAGDB(db_path, "1", backend=backend)
    try:
        owner = db.capture_chat_write_admission() if owner_already_admitted else None
        assert db.soft_delete_conversation(chat_id, 1)
        monkeypatch.setattr(character_chat_sessions, "_active_chat_sync_service", lambda *_args: None)
        response = await delete_chat_over_http(db, chat_id, expected_version=2)
        assert response.status_code == 204, response.text
        chat, claim, references, work = graph(db, chat_id, "historical-claim")
        assert (chat, claim["state"], references) == (None, "released", ())
        (blocked,) = work
        assert (blocked["state"], blocked["blocker_code"]) == ("blocked", "native_ownership_repair_required")
        if owner:
            assert blocked["owner_namespace_id"] == owner.owner_namespace_id
        with db.transaction() as conn:
            operation = conn.execute(
                "SELECT admission_namespace_id, state FROM native_chat_operations WHERE operation_id = 'old'",
            ).fetchone()
            assert (operation["admission_namespace_id"], operation["state"]) == (None, "gone")
            assert db.native_erasure.list_due_work(after_work_id="", limit=10, now=datetime.now(timezone.utc), conn=conn) == ()
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def add_sibling_claim(db, claim_id):
    other = db.add_conversation({"title": "Sibling"})
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_asset_claims "
            "(client_id, claim_id, owner_key, conversation_id, candidate_id, asset_id, asset_revision, "
            "content_hash, size_bytes, mime_type, representation, state, created_at, updated_at) "
            "SELECT client_id, 'other-claim', owner_key, ?, candidate_id, 'other-asset', asset_revision, "
            "content_hash, size_bytes, mime_type, representation, state, created_at, updated_at "
            "FROM native_chat_asset_claims WHERE claim_id = ?",
            (other, claim_id),
        )
    return other


async def test_purge_preserves_other_live_claims_until_the_last_release(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    _, chat_id, claim, _ = await reference_case(db, tmp_path, monkeypatch)
    other = add_sibling_claim(db, claim["claim_id"])

    assert db.hard_delete_conversation(chat_id)
    _, released, _, pending = graph(db, chat_id, claim["claim_id"])
    assert (released["state"], pending) == ("released", ())
    sibling, live, _, _ = graph(db, other, "other-claim")
    assert sibling["title"] == "Sibling" and live["state"] == "live"

    assert db.hard_delete_conversation(other)
    _, last, _, pending = graph(db, other, "other-claim")
    assert (last["state"], len(pending)) == ("released", 1)


async def test_native_purge_refuses_nested_caller_transaction(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    _, chat_id, claim, _ = await reference_case(db, tmp_path, monkeypatch)
    before = graph(db, chat_id, claim["claim_id"])
    with db.transaction():
        unrelated = db.add_conversation({"title": "Caller-owned work"})
        with pytest.raises(ConflictError, match="native_purge_transaction_required"):
            db.hard_delete_conversation(chat_id)
    assert graph(db, chat_id, claim["claim_id"]) == before
    with db.transaction():
        assert db.get_conversation_by_id(unrelated)["title"] == "Caller-owned work"


@pytest.mark.parametrize("changes", [1, 3])
async def test_operation_set_changes_retry_the_whole_purge(native_fork_db, tmp_path, monkeypatch, changes):
    db = native_fork_db
    _, chat_id, claim, _ = await reference_case(db, tmp_path, monkeypatch)
    before = graph(db, chat_id, claim["claim_id"])
    original = db.native_forks.hard_purge_operation_bindings
    attempts = []

    def grow(client_id, conversation_id, *, conn, lock=False):
        keys = original(client_id, conversation_id, conn=conn, lock=lock)
        if lock:
            assert conn.execute(
                "SELECT state FROM native_chat_asset_claims WHERE claim_id = ?", (claim["claim_id"],),
            ).fetchone()["state"] == "live"
            attempts.append(keys)
        elif len(attempts) <= changes:
            return (*keys, ("native_fork_v1", "late-binding", None))
        return keys

    monkeypatch.setattr(db.native_forks, "hard_purge_operation_bindings", grow)
    if changes == 3:
        with pytest.raises(ConflictError, match="native_purge_operation_bindings_changed"):
            db.hard_delete_conversation(chat_id)
        assert graph(db, chat_id, claim["claim_id"]) == before
        assert len(attempts) == 3
    else:
        assert db.hard_delete_conversation(chat_id)
        assert len(attempts) == 2
        assert graph(db, chat_id, claim["claim_id"])[1]["state"] == "released"


@pytest.mark.postgres
@pytest.mark.parametrize("native_fork_db", ["postgres"], indirect=True)
async def test_postgres_concurrent_purges_commit_only_one_last_claim_work_item(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    _, chat_id, claim, _ = await reference_case(db, tmp_path, monkeypatch)
    sibling = add_sibling_claim(db, claim["claim_id"])
    first_released, allow_commit, second_started = Event(), Event(), Event()
    pids = {}
    original = db.native_assets.release_conversation

    def hold_first_release(client_id, conversation_id, *, conn):
        released = original(client_id, conversation_id, conn=conn)
        if conversation_id == chat_id:
            assert released.candidates == ()
            first_released.set()
            assert allow_commit.wait(20)
        return released

    def purge(conversation_id):
        try:
            pids[conversation_id] = _warm_worker(db)
            if conversation_id == sibling:
                second_started.set()
            return db.hard_delete_conversation(conversation_id)
        finally:
            db.close_connection()

    monkeypatch.setattr(db.native_assets, "release_conversation", hold_first_release)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(purge, chat_id)
        try:
            assert first_released.wait(20)
            second = executor.submit(purge, sibling)
            assert second_started.wait(20)
            with db.transaction() as conn:
                _assert_pg_blocker(conn, pids[sibling], pids[chat_id], second)
        finally:
            allow_commit.set()
        assert first.result(timeout=20)
        assert second.result(timeout=20)

    first_chat, first_claim, first_refs, pending = graph(db, chat_id, claim["claim_id"])
    second_chat, second_claim, second_refs, same_pending = graph(db, sibling, "other-claim")
    assert (first_chat, first_claim["state"], first_refs) == (None, "released", ())
    assert (second_chat, second_claim["state"], second_refs) == (None, "released", ())
    assert len(pending) == 1 and pending == same_pending
