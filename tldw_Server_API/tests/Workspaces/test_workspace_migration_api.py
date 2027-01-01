"""Tests for Research Workspace migration protocol endpoints."""
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspace_migrations
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError

_MANIFEST_HASH = "a" * 64
_CHUNK_HASH = "b" * 64
_OTHER_CHUNK_HASH = "c" * 64


@pytest.fixture
def db(tmp_path):
    d = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    d.add_character_card({"name": "Test Char"})
    return d


@pytest.fixture
def workspace_fastapi_app():
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(workspace_migrations.router, prefix="/api/v1/workspaces")
    return app


@pytest.fixture
def workspace_client(workspace_fastapi_app: FastAPI, db: CharactersRAGDB):
    async def _allow_rate_limit() -> None:
        return None

    async def _user() -> User:
        return User(
            id=1,
            username="testuser",
            email="test@example.com",
            is_active=True,
            roles=["admin"],
            is_admin=True,
        )

    def _db() -> CharactersRAGDB:
        return db

    workspace_fastapi_app.dependency_overrides[get_request_user] = _user
    workspace_fastapi_app.dependency_overrides[get_chacha_db_for_user] = _db
    workspace_fastapi_app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit
    workspace_fastapi_app.dependency_overrides[WORKSPACES_WRITE_RATE_LIMIT] = _allow_rate_limit
    try:
        with TestClient(workspace_fastapi_app, raise_server_exceptions=False) as client:
            yield client
    finally:
        workspace_fastapi_app.dependency_overrides.pop(get_request_user, None)
        workspace_fastapi_app.dependency_overrides.pop(get_chacha_db_for_user, None)
        workspace_fastapi_app.dependency_overrides.pop(WORKSPACES_READ_RATE_LIMIT, None)
        workspace_fastapi_app.dependency_overrides.pop(WORKSPACES_WRITE_RATE_LIMIT, None)


def _session_payload(**overrides):
    payload = {
        "id": "mig-1",
        "idempotency_key": "legacy-import-1",
        "target_workspace_id": "rw-import-1",
        "target_workspace_name": "Migrated Research Workspace",
        "source_product": "research-workspace-webui",
        "manifest_hash": _MANIFEST_HASH,
        "declared_chunks": [
            {
                "id": "chunk-1",
                "sha256": _CHUNK_HASH,
                "byte_count": 64,
                "chunk_kind": "workspace_bundle",
            }
        ],
        "manifest": {
            "workspace": {"legacy_id": "local-workspace", "name": "Local Workspace"},
            "sources": [{"id": "src-1", "title": "Notebook export"}],
        },
        "diagnostics": {
            "legacy_storage_keys": ["tldw-workspace"],
            "local_inventory_status": "eligible_for_import",
        },
    }
    payload.update(overrides)
    return payload


def _create_session(client: TestClient, **overrides):
    response = client.post("/api/v1/workspaces/migrations", json=_session_payload(**overrides))
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.integration
def test_workspace_migration_session_create_read_and_route_order(workspace_client):
    created = _create_session(workspace_client)

    assert created["id"] == "mig-1"
    assert created["target_workspace_id"] == "rw-import-1"
    assert created["status"] == "created"
    assert created["declared_chunk_count"] == 1
    assert created["accepted_chunk_count"] == 0
    assert created["missing_chunk_ids"] == ["chunk-1"]
    assert created["client_delete_eligible"] is False
    assert created["recovery_manifest"]["can_delete_legacy_storage"] is False

    fetched = workspace_client.get("/api/v1/workspaces/migrations/mig-1")
    assert fetched.status_code == 200, fetched.text
    assert fetched.json()["id"] == "mig-1"

    not_a_workspace = workspace_client.get("/api/v1/workspaces/migrations")
    assert not_a_workspace.status_code != 404, not_a_workspace.text


@pytest.mark.integration
@pytest.mark.parametrize("session_count", [0, 1, 100])
def test_workspace_migration_list_bounds_hydration_reads(workspace_client, db, monkeypatch, session_count):
    for number in range(session_count):
        db.workspace_store.upsert_workspace_migration_session(
            _session_payload(id=f"mig-{number}", idempotency_key=f"key-{number}")
        )

    projections = []
    execute = db.execute_query

    def record_query(query, *args, **kwargs):
        cursor = execute(query, *args, **kwargs)
        if cursor.description:
            projections.append({column[0] for column in cursor.description})
        return cursor

    monkeypatch.setattr(db, "execute_query", record_query)
    response = workspace_client.get("/api/v1/workspaces/migrations")
    assert response.status_code == 200, response.text
    assert len(response.json()) == session_count
    assert len(projections) <= (2 if session_count else 1)
    assert all(columns.isdisjoint({"manifest_json", "diagnostics_json"}) for columns in projections)


@pytest.mark.integration
def test_workspace_migration_list_matches_details_and_orders_receipts(workspace_client, db):
    route = "/api/v1/workspaces/migrations"
    receipt = {"sha256": _CHUNK_HASH, "byte_count": 0}
    declared = [dict(receipt, id=chunk_id) for chunk_id in ("c", "b", "a", "missing")]
    for migration_id, chunk_ids in [("first", ["c", "b", "a"]), ("second", ["b"]), ("empty", [])]:
        _create_session(workspace_client, id=migration_id, idempotency_key=migration_id, declared_chunks=declared)
        for chunk_id in chunk_ids:
            db.workspace_store.add_workspace_migration_chunk(
                migration_id, chunk_id, dict(receipt, metadata={"session": migration_id})
            )
    with db.transaction() as conn:
        conn.execute(
            "UPDATE workspace_migration_chunks SET accepted_at = CASE id WHEN 'c' THEN '2025-01-01' ELSE '2025-01-02' END"
        )

    response = workspace_client.get(route)
    assert response.status_code == 200, response.text
    sessions = {item["id"]: item for item in response.json()}
    assert set(sessions) == {"first", "second", "empty"}
    for migration_id, session in sessions.items():
        detail = workspace_client.get(f"{route}/{migration_id}")
        assert detail.status_code == 200, detail.text
        assert session == detail.json()
    assert [chunk["id"] for chunk in sessions["first"]["chunks"]] == ["c", "a", "b"]
    assert sessions["first"]["missing_chunk_ids"] == ["missing"]
    assert sessions["second"]["chunks"][0]["metadata"] == {"session": "second"}
    assert sessions["empty"]["chunks"] == []


@pytest.mark.integration
def test_migration_shared_store_projects_owned_history_and_sqlite_uses_file_scope(db):
    """Exercise the shared SQL predicates against real rows independently of PostgreSQL availability."""
    peer = CharactersRAGDB(db.db_path_str, client_id="peer")
    try:
        for handle, name in [(db, "home"), (peer, "away")]:
            handle.workspace_store.upsert_workspace_migration_session(
                _session_payload(id=name, idempotency_key=name, target_workspace_id=name)
            )
            handle.workspace_store.add_workspace_migration_chunk(name, "chunk-1", {"sha256": _CHUNK_HASH, "byte_count": 64})
        with db.transaction() as conn:
            conn.execute("UPDATE workspaces SET deleted = ? WHERE id = ?", (1, "home"))
        assert {row["id"] for row in db.workspace_store.list_workspace_migration_sessions()} == {"home", "away"}

        shared = WorkspaceStore(SimpleNamespace(
            backend_type=BackendType.POSTGRESQL, client_id=db.client_id, execute_query=db.execute_query,
        ))
        assert [row["id"] for row in shared.list_workspace_migration_sessions(limit=1)] == ["home"]
        home = shared.get_workspace_migration_session("home")
        assert [row["id"] for row in home["_chunks"]] == ["chunk-1"]
        assert shared.get_workspace_migration_session("away") is None
        assert shared._get_workspace_migration_session_by_idempotency_key("away") is None
        assert shared._get_workspace_migration_chunk("away", "chunk-1") is None
        assert shared._list_workspace_migration_chunks("away") == []
    finally:
        peer.close_all_connections()


@pytest.mark.integration
@pytest.mark.parametrize("chunk_count", [1, 512])
def test_workspace_migration_upload_reads_no_unrelated_receipts(db, monkeypatch, chunk_count):
    receipt = {"sha256": _CHUNK_HASH, "byte_count": 0}
    declared = [dict(receipt, id=f"chunk-{number}") for number in range(chunk_count)]
    db.workspace_store.upsert_workspace_migration_session(_session_payload(declared_chunks=declared))

    conn = db.get_connection()
    make_row = conn.row_factory
    unrelated_rows = 0
    session_columns = set()

    def count_receipt(cursor, values):
        nonlocal unrelated_rows
        row = make_row(cursor, values)
        columns = row.keys()
        if "declared_chunks_json" in columns:
            session_columns.update(columns)
        if "migration_id" in columns and row["id"] != chunk_id:
            unrelated_rows += 1
        return row

    monkeypatch.setattr(conn, "row_factory", count_receipt)
    for declaration in declared:
        chunk_id = declaration["id"]
        accepted = db.workspace_store.add_workspace_migration_chunk("mig-1", chunk_id, receipt)
        assert accepted["id"] == chunk_id
    assert unrelated_rows == 0
    assert session_columns.isdisjoint({"manifest_json", "diagnostics_json", "recovery_manifest_json"})


@pytest.mark.integration
def test_workspace_migration_chunk_rejects_missing_undeclared_and_finalized(workspace_client):
    route = "/api/v1/workspaces/migrations/mig-1"
    receipt = {"sha256": _CHUNK_HASH, "byte_count": 64}
    missing = workspace_client.put(f"{route}/chunks/chunk-1", json=receipt)
    assert missing.status_code == 409, missing.text
    assert missing.json().get("detail")
    _create_session(workspace_client)
    undeclared = workspace_client.put(f"{route}/chunks/unknown", json=receipt)
    assert undeclared.status_code == 409, undeclared.text
    assert undeclared.json().get("detail")
    accepted = workspace_client.put(f"{route}/chunks/chunk-1", json=receipt)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["id"] == "chunk-1"
    finalized = workspace_client.post(f"{route}/finalize", json={"manifest_hash": _MANIFEST_HASH})
    assert finalized.status_code == 200, finalized.text
    assert finalized.json()["status"] == "finalized"
    replay = workspace_client.put(f"{route}/chunks/chunk-1", json=receipt)
    assert replay.status_code == 409, replay.text
    assert replay.json().get("detail")


@pytest.mark.integration
def test_workspace_migration_standalone_selects_opt_into_read_scope(db, monkeypatch):
    payload = _session_payload()
    store = db.workspace_store
    store.upsert_workspace_migration_session(payload)
    execute = db.execute_query
    scoped = []
    unscoped = []

    def record_scope(query, *args, **kwargs):
        if "FROM workspace_migration_" in query:
            (scoped if kwargs.get("read_only") else unscoped).append(query)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", record_scope)
    sessions = store.list_workspace_migration_sessions()
    upserted, created = store.upsert_workspace_migration_session(payload)
    chunk = store.add_workspace_migration_chunk("mig-1", "chunk-1", {"sha256": _CHUNK_HASH, "byte_count": 64})
    assert [row["id"] for row in sessions] == ["mig-1"]
    assert upserted["id"] == "mig-1"
    assert created is False
    assert chunk["id"] == "chunk-1"
    assert scoped
    assert unscoped == []


@pytest.mark.integration
def test_postgres_migration_reads_and_replays_respect_caller_transaction(pg_restricted_backend, monkeypatch):
    db = CharactersRAGDB(":memory:", client_id="1", backend=pg_restricted_backend)
    try:
        store = db.workspace_store
        payload = _session_payload()
        receipt = {"sha256": _CHUNK_HASH, "byte_count": 64}
        store.upsert_workspace_migration_session(payload)
        conn = db.get_connection()
        conn.rollback()
        original = store.add_workspace_migration_chunk("mig-1", "chunk-1", receipt)
        assert conn.info.transaction_status.name == "IDLE"
        before = store.get_workspace_migration_session("mig-1")
        # Exercise a unique-key collision even when the first receipt lookup misses.
        with monkeypatch.context() as patch:
            lookup = store._get_workspace_migration_chunk

            def first_lookup_misses(*args):
                patch.setattr(store, "_get_workspace_migration_chunk", lookup)
                return None

            patch.setattr(store, "_get_workspace_migration_chunk", first_lookup_misses)
            assert store.add_workspace_migration_chunk("mig-1", "chunk-1", receipt) == original
        assert store.get_workspace_migration_session("mig-1") == before
        assert conn.info.transaction_status.name == "IDLE"
        store.list_workspace_migration_sessions()
        assert conn.info.transaction_status.name == "IDLE"
        store.upsert_workspace_migration_session(payload)
        assert conn.info.transaction_status.name == "IDLE"
        with pytest.raises(ConflictError):
            store.add_workspace_migration_chunk("missing", "chunk-1", receipt)
        assert conn.info.transaction_status.name == "IDLE"

        conn.execute("UPDATE workspace_migration_sessions SET target_workspace_name = ? WHERE id = ?", ("Pending", "mig-1"))
        assert store.list_workspace_migration_sessions()[0]["target_workspace_name"] == "Pending"
        store.add_workspace_migration_chunk("mig-1", "chunk-1", receipt)
        assert conn.info.transaction_status.name == "INTRANS"
        conn.rollback()
        assert store.get_workspace_migration_session("mig-1")["target_workspace_name"] == payload["target_workspace_name"]
        assert conn.info.transaction_status.name == "IDLE"
    finally:
        db.close_all_connections()


@pytest.mark.integration
@pytest.mark.parametrize("first_writer", ["finalize", "same", "different"])
def test_workspace_migration_upload_observes_prior_writer_at_transaction_entry(workspace_client, db, monkeypatch, first_writer):
    db.workspace_store.upsert_workspace_migration_session(_session_payload(declared_chunks=[]))
    other = CharactersRAGDB(db.db_path_str, client_id="user-1")
    winner = {}
    receipt = {"sha256": _CHUNK_HASH, "byte_count": 0}
    transaction = db.transaction

    def after_other_writer(*args, **kwargs):
        if first_writer == "finalize":
            other.workspace_store.finalize_workspace_migration("mig-1", {"manifest_hash": _MANIFEST_HASH})
        else:
            competing = dict(receipt, metadata={"writer": "first"})
            if first_writer == "different":
                competing["sha256"] = _OTHER_CHUNK_HASH
            other.workspace_store.add_workspace_migration_chunk("mig-1", "chunk-1", competing)
        winner.update(other.workspace_store.get_workspace_migration_session("mig-1"))
        return transaction(*args, **kwargs)

    monkeypatch.setattr(db, "transaction", after_other_writer)
    try:
        response = workspace_client.put("/api/v1/workspaces/migrations/mig-1/chunks/chunk-1", json=receipt)
        if first_writer == "same":
            assert response.status_code == 200, response.text
            assert response.json()["metadata"] == {"writer": "first"}
        else:
            assert response.status_code == 409, response.text
        assert db.workspace_store.get_workspace_migration_session("mig-1") == winner
    finally:
        other.close_all_connections()


@pytest.mark.integration
def test_workspace_migration_finalize_includes_receipt_committed_before_transaction(db, monkeypatch):
    db.workspace_store.upsert_workspace_migration_session(_session_payload(declared_chunks=[]))
    other = CharactersRAGDB(db.db_path_str, client_id="user-1")
    transaction = db.transaction

    def after_receipt(*args, **kwargs):
        other.workspace_store.add_workspace_migration_chunk("mig-1", "chunk-1", {"sha256": _CHUNK_HASH, "byte_count": 0})
        return transaction(*args, **kwargs)

    monkeypatch.setattr(db, "transaction", after_receipt)
    try:
        session = db.workspace_store.finalize_workspace_migration("mig-1", {"manifest_hash": _MANIFEST_HASH})
        assert json.loads(session["recovery_manifest_json"])["accepted_chunk_count"] == len(session["_chunks"]) == 1
    finally:
        other.close_all_connections()


@pytest.mark.integration
def test_workspace_migration_create_is_idempotent_for_same_manifest(workspace_client):
    first = _create_session(workspace_client)
    second = workspace_client.post("/api/v1/workspaces/migrations", json=_session_payload())

    assert second.status_code == 200, second.text
    assert second.json()["id"] == first["id"]
    assert second.json()["manifest_hash"] == _MANIFEST_HASH


@pytest.mark.integration
def test_workspace_migration_create_conflicts_for_same_id_different_manifest(workspace_client):
    _create_session(workspace_client)

    response = workspace_client.post(
        "/api/v1/workspaces/migrations",
        json=_session_payload(manifest_hash="d" * 64),
    )

    assert response.status_code == 409, response.text


@pytest.mark.integration
def test_workspace_migration_chunk_receipt_is_idempotent_and_conflict_checked(workspace_client):
    _create_session(workspace_client)

    accepted = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 64,
            "chunk_kind": "workspace_bundle",
            "metadata": {"source_count": 1},
        },
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["id"] == "chunk-1"
    assert accepted.json()["status"] == "accepted"

    duplicate = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 64,
            "chunk_kind": "workspace_bundle",
            "metadata": {"source_count": 2},
        },
    )
    assert duplicate.status_code == 200, duplicate.text
    assert duplicate.json() == accepted.json()

    conflicting = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _OTHER_CHUNK_HASH,
            "byte_count": 64,
            "chunk_kind": "workspace_bundle",
        },
    )
    assert conflicting.status_code == 409, conflicting.text


@pytest.mark.integration
def test_workspace_migration_finalize_requires_all_receipts_but_retains_content(workspace_client):
    _create_session(
        workspace_client,
        declared_chunks=[
            {
                "id": "chunk-1",
                "sha256": _CHUNK_HASH,
                "byte_count": 64,
                "chunk_kind": "workspace_bundle",
            },
            {
                "id": "chunk-2",
                "sha256": _OTHER_CHUNK_HASH,
                "byte_count": 32,
                "chunk_kind": "artifact_payloads",
            },
        ],
    )

    premature = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/finalize",
        json={"manifest_hash": _MANIFEST_HASH},
    )
    assert premature.status_code == 409, premature.text
    assert premature.json()["detail"]["missing_chunk_ids"] == ["chunk-1", "chunk-2"]

    for chunk_id, chunk_hash, byte_count, kind in (
        ("chunk-1", _CHUNK_HASH, 64, "workspace_bundle"),
        ("chunk-2", _OTHER_CHUNK_HASH, 32, "artifact_payloads"),
    ):
        accepted = workspace_client.put(
            f"/api/v1/workspaces/migrations/mig-1/chunks/{chunk_id}",
            json={
                "sha256": chunk_hash,
                "byte_count": byte_count,
                "chunk_kind": kind,
            },
        )
        assert accepted.status_code == 200, accepted.text

    finalized = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/finalize",
        json={"manifest_hash": _MANIFEST_HASH},
    )
    assert finalized.status_code == 200, finalized.text
    body = finalized.json()
    assert body["status"] == "finalized"
    assert body["accepted_chunk_count"] == 2
    assert body["missing_chunk_ids"] == []
    assert body["client_delete_eligible"] is False
    assert body["recovery_manifest"]["can_delete_legacy_storage"] is False
    assert body["recovery_manifest"]["server_readback_verified"] is False
    assert body["recovery_manifest"]["verification_status"] == "content_not_migrated"  # nosec B101 -- Pytest verifies retained migration data and refused deletion.

    delete_ack = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/client-delete-ack",
        json={"acknowledged_manifest_hash": _MANIFEST_HASH},
    )
    assert delete_ack.status_code == 409, delete_ack.text
    assert delete_ack.json()["detail"]  # nosec B101 -- Pytest verifies retained migration data and refused deletion.

    duplicate_ack = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/client-delete-ack",
        json={"acknowledged_manifest_hash": _MANIFEST_HASH},
    )
    assert duplicate_ack.status_code == 409, duplicate_ack.text  # nosec B101 -- Pytest verifies retained migration data and refused deletion.


@pytest.mark.integration
def test_workspace_migration_delete_verification_reports_missing_chunks(workspace_client, db):
    _create_session(
        workspace_client,
        declared_chunks=[
            {
                "id": "chunk-1",
                "sha256": _CHUNK_HASH,
                "byte_count": 64,
                "chunk_kind": "workspace_bundle",
            },
            {
                "id": "chunk-2",
                "sha256": _OTHER_CHUNK_HASH,
                "byte_count": 32,
                "chunk_kind": "artifact_payloads",
            },
        ],
    )
    accepted = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 64,
            "chunk_kind": "workspace_bundle",
        },
    )
    assert accepted.status_code == 200, accepted.text

    session = db.workspace_store.get_workspace_migration_session("mig-1")
    assert session is not None
    verification = db.workspace_store._verify_workspace_migration_delete_eligibility(session)

    assert verification["eligible"] is False
    assert verification["status"] == "missing_chunks"
    assert verification["missing_chunk_ids"] == ["chunk-2"]


@pytest.mark.integration
def test_workspace_migration_zero_chunk_finalize_remains_delete_ineligible(workspace_client):
    _create_session(workspace_client, declared_chunks=[])

    finalized = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/finalize",
        json={"manifest_hash": _MANIFEST_HASH},
    )
    assert finalized.status_code == 200, finalized.text
    body = finalized.json()
    assert body["status"] == "finalized"
    assert body["declared_chunk_count"] == 0
    assert body["accepted_chunk_count"] == 0
    assert body["missing_chunk_ids"] == []
    assert body["client_delete_eligible"] is False
    assert body["recovery_manifest"]["can_delete_legacy_storage"] is False
    assert body["recovery_manifest"]["server_readback_verified"] is False
    assert body["recovery_manifest"]["verification_status"] == "no_declared_chunks"

    delete_ack = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/client-delete-ack",
        json={"acknowledged_manifest_hash": _MANIFEST_HASH},
    )
    assert delete_ack.status_code == 409, delete_ack.text


@pytest.mark.integration
def test_workspace_migration_client_delete_ack_requires_matching_manifest(workspace_client):
    _create_session(workspace_client)

    accepted = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 64,
            "chunk_kind": "workspace_bundle",
        },
    )
    assert accepted.status_code == 200, accepted.text

    finalized = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/finalize",
        json={"manifest_hash": _MANIFEST_HASH},
    )
    assert finalized.status_code == 200, finalized.text
    assert finalized.json()["client_delete_eligible"] is False  # nosec B101 -- Pytest verifies retained migration data and refused deletion.

    delete_ack = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/client-delete-ack",
        json={"acknowledged_manifest_hash": "d" * 64},
    )
    assert delete_ack.status_code == 409, delete_ack.text


@pytest.mark.integration
def test_workspace_migration_failed_readback_verification_remains_recoverable(workspace_client, db):
    _create_session(workspace_client)

    accepted = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 64,
            "chunk_kind": "workspace_bundle",
        },
    )
    assert accepted.status_code == 200, accepted.text

    with db.transaction() as conn:
        conn.execute(
            "UPDATE workspace_migration_chunks SET sha256 = ? WHERE migration_id = ? AND id = ?",
            ("e" * 64, "mig-1", "chunk-1"),
        )

    finalized = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/finalize",
        json={"manifest_hash": _MANIFEST_HASH},
    )
    assert finalized.status_code == 200, finalized.text
    body = finalized.json()
    assert body["status"] == "finalized"
    assert body["client_delete_eligible"] is False  # nosec B101 -- Pytest verifies retained migration data and refused deletion.
    assert body["recovery_manifest"]["can_delete_legacy_storage"] is False  # nosec B101 -- Pytest verifies retained migration data and refused deletion.
    assert body["recovery_manifest"]["server_readback_verified"] is False  # nosec B101 -- Pytest verifies retained migration data and refused deletion.
    assert body["recovery_manifest"]["verification_status"] == "verification_failed"
    assert body["recovery_manifest"]["mismatch_chunk_ids"] == ["chunk-1"]

    delete_ack = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/client-delete-ack",
        json={"acknowledged_manifest_hash": _MANIFEST_HASH},
    )
    assert delete_ack.status_code == 409, delete_ack.text  # nosec B101 -- Pytest verifies retained migration data and refused deletion.


@pytest.mark.integration
def test_workspace_migration_accepts_declared_zero_byte_chunk(workspace_client):
    _create_session(
        workspace_client,
        declared_chunks=[
            {
                "id": "chunk-empty",
                "sha256": _CHUNK_HASH,
                "byte_count": 0,
                "chunk_kind": "workspace_bundle",
            }
        ],
    )

    accepted = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-empty",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 0,
            "chunk_kind": "workspace_bundle",
        },
    )

    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["byte_count"] == 0


@pytest.mark.integration
def test_workspace_migration_rejects_oversized_chunk_receipt(workspace_client):
    _create_session(workspace_client)

    response = workspace_client.put(
        "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
        json={
            "sha256": _CHUNK_HASH,
            "byte_count": 2 * 1024 * 1024 + 1,
            "chunk_kind": "workspace_bundle",
        },
    )

    assert response.status_code == 422, response.text


@pytest.mark.integration
def test_workspace_migration_missing_receipt_byte_count_precedes_session_lookup(db):
    with pytest.raises(InputError, match="byte_count must be an integer"):
        db.workspace_store.add_workspace_migration_chunk("missing-migration", "chunk-1", {"sha256": _CHUNK_HASH, "byte_count": None})


@pytest.mark.integration
def test_workspace_migration_stored_missing_declared_byte_count_remains_ineligible(db):
    payload = _session_payload()
    db.workspace_store.upsert_workspace_migration_session(payload)
    receipt = {"sha256": _CHUNK_HASH, "byte_count": 64, "chunk_kind": "workspace_bundle"}
    db.workspace_store.add_workspace_migration_chunk("mig-1", "chunk-1", receipt)
    payload["declared_chunks"][0]["byte_count"] = None
    with db.transaction() as conn:
        conn.execute(
            "UPDATE workspace_migration_sessions SET declared_chunks_json = ? WHERE id = ?",
            (json.dumps(payload["declared_chunks"]), "mig-1"),
        )

    with pytest.raises(ConflictError, match="invalid byte count") as exc_info:
        db.workspace_store.add_workspace_migration_chunk("mig-1", "chunk-1", receipt)
    assert exc_info.value.entity == "workspace_migration_chunks"
    assert exc_info.value.entity_id == "chunk-1"
    session = db.workspace_store.get_workspace_migration_session("mig-1")
    assert session is not None
    verification = db.workspace_store._verify_workspace_migration_delete_eligibility(session)
    assert verification["eligible"] is False
    assert verification["mismatch_chunk_ids"] == ["chunk-1"]


@pytest.mark.integration
def test_workspace_migration_missing_decoded_receipt_byte_count_remains_ineligible(db):
    db.workspace_store.upsert_workspace_migration_session(_session_payload())
    db.workspace_store.add_workspace_migration_chunk("mig-1", "chunk-1", {"sha256": _CHUNK_HASH, "byte_count": 64})
    session = db.workspace_store.get_workspace_migration_session("mig-1")
    assert session is not None
    session["_chunks"][0]["byte_count"] = None
    verification = db.workspace_store._verify_workspace_migration_delete_eligibility(session)
    assert verification["eligible"] is False
    assert verification["mismatch_chunk_ids"] == ["chunk-1"]

@pytest.mark.integration
def test_old_finalized_hash_receipt_never_authorizes_content_deletion(workspace_client, db):
    _create_session(workspace_client)
    receipt = {"sha256": _CHUNK_HASH, "byte_count": 64, "chunk_kind": "workspace_bundle"}
    db.workspace_store.add_workspace_migration_chunk("mig-1", "chunk-1", receipt)
    db.workspace_store.finalize_workspace_migration("mig-1", {"manifest_hash": _MANIFEST_HASH})
    with db.transaction() as conn:
        conn.execute(
            "UPDATE workspace_migration_sessions SET client_delete_eligible = ?, recovery_manifest_json = ? WHERE id = ?",
            (1, json.dumps({"client_delete_eligible": True, "can_delete_legacy_storage": True,
                            "server_readback_verified": True}), "mig-1"),
        )
    for url in ("/api/v1/workspaces/migrations/mig-1", "/api/v1/workspaces/migrations"):
        response = workspace_client.get(url)
        assert response.status_code == 200, response.text  # nosec B101 - real API response.
        body = response.json()
        row = body[0] if isinstance(body, list) else body
        assert row["client_delete_eligible"] is False  # nosec B101 - hash-only receipts cannot attest content.
        assert row["recovery_manifest"]["server_readback_verified"] is False  # nosec B101 - no content readback.
    denied = workspace_client.post(
        "/api/v1/workspaces/migrations/mig-1/client-delete-ack",
        json={"acknowledged_manifest_hash": _MANIFEST_HASH},
    )
    assert denied.status_code == 409, denied.text  # nosec B101 - old receipts cannot enable destructive acknowledgement.
