"""Workspace upserts must refuse invisible PostgreSQL IDs without server errors."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Response

from tldw_Server_API.app.api.v1.endpoints import workspace_migrations, workspaces
from tldw_Server_API.app.api.v1.schemas.workspace_schemas import WorkspaceMigrationCreateRequest, WorkspaceUpsertRequest
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError

pytestmark = pytest.mark.integration


@pytest.fixture
def owners(pg_restricted_backend, tmp_path):
    """Use the official shared database under its non-bypass owner role."""
    alice = CharactersRAGDB(tmp_path / "alice.db", client_id="1", backend=pg_restricted_backend)
    bob = CharactersRAGDB(tmp_path / "bob.db", client_id="2", backend=pg_restricted_backend)
    try:
        yield alice, bob
    finally:
        alice.close_all_connections()
        bob.close_all_connections()


def test_foreign_workspace_artifact_reads_return_404(owners):
    alice, bob = owners
    alice.workspace_store.upsert_workspace("private-workspace", "Owned workspace")
    alice.workspace_store.add_workspace_artifact("private-workspace", {"id": "report", "title": "Private", "artifact_type": "report"})
    request = {"db": bob, "current_user": SimpleNamespace(id=2)}
    with pytest.raises(HTTPException) as inventory:
        workspaces.list_artifact_revisions("private-workspace", **request)
    with pytest.raises(HTTPException) as detail:
        workspaces.get_artifact("private-workspace", "report", **request)
    assert inventory.value.status_code == detail.value.status_code == 404


def test_foreign_workspace_put_returns_404_and_preserves_owner(owners):
    alice, bob = owners
    before = alice.workspace_store.upsert_workspace("private-workspace", "Alice private workspace")
    assert bob.workspace_store.get_workspace(before["id"]) is None  # nosec B101 - pytest boundary oracle.
    try:
        with pytest.raises(HTTPException) as error:
            asyncio.run(
                workspaces.upsert_workspace(
                    before["id"],
                    WorkspaceUpsertRequest(name="Forbidden Bob edit"),
                    db=bob,
                    current_user=SimpleNamespace(id=2),
                )
            )
        assert (error.value.status_code, error.value.detail) == (404, "Workspace not found")  # nosec B101 - pytest public response oracle.
    finally:
        assert alice.workspace_store.get_workspace(before["id"]) == before  # nosec B101 - pytest full-row preservation oracle.
    assert bob.workspace_store.list_workspaces() == []  # nosec B101 - pytest no-copy oracle.
    created = bob.workspace_store.upsert_workspace("bob-workspace", "Bob workspace")
    assert bob.workspace_store.get_workspace(created["id"]) == created  # nosec B101 - pytest post-error connection reuse oracle.


@pytest.mark.parametrize("via_api", [False, True])
def test_foreign_workspace_migration_cannot_claim_target(owners, via_api):
    alice, bob = owners
    before = alice.workspace_store.upsert_workspace("private-target", "Alice target")
    payload = {
        "id": "bob-migration",
        "idempotency_key": "bob-key",
        "target_workspace_id": before["id"],
        "target_workspace_name": "Bob target",
        "manifest_hash": "a" * 64,
    }
    try:
        if via_api:
            with pytest.raises(HTTPException) as error:
                asyncio.run(
                    workspace_migrations.create_workspace_migration(
                        WorkspaceMigrationCreateRequest(**payload),
                        Response(),
                        db=bob,
                        current_user=SimpleNamespace(id=2),
                    )
                )
            assert (error.value.status_code, error.value.detail) == (404, "Workspace not found")  # nosec B101 - pytest migration response oracle.
        else:
            with pytest.raises(NotFoundError, match="^Workspace not found$"):
                bob.workspace_store.upsert_workspace_migration_session(payload)
    finally:
        assert alice.workspace_store.get_workspace(before["id"]) == before  # nosec B101 - pytest full-row preservation oracle.
    assert bob.workspace_store.get_workspace_migration_session("bob-migration") is None  # nosec B101 - pytest no-session oracle.


def test_postgres_migration_receipts_follow_target_workspace_owner(owners):
    alice, bob = owners
    receipt = {"byte_count": 0, "sha256": "b" * 64}
    finalize = {"manifest_hash": "a" * 64}
    for db, name in [(alice, "first"), (bob, "second")]:
        db.workspace_store.upsert_workspace_migration_session({
            "id": name, "idempotency_key": name, "target_workspace_id": name,
            "target_workspace_name": name, "declared_chunks": [], **finalize,
        })
        db.workspace_store.add_workspace_migration_chunk(name, "receipt", receipt)
    with alice.transaction() as conn:
        conn.execute("UPDATE workspaces SET deleted = ? WHERE id = ?", (True, "first"))

    for db, mine, theirs in [(alice, "first", "second"), (bob, "second", "first")]:
        store = db.workspace_store
        assert [row["id"] for row in store.list_workspace_migration_sessions()] == [mine]
        assert store.get_workspace_migration_session(mine)["_chunks"][0]["id"] == "receipt"
        assert store.get_workspace_migration_session(theirs) is None
        assert store._get_workspace_migration_session_by_idempotency_key(theirs) is None
        with pytest.raises(ConflictError, match="not found"):
            store.add_workspace_migration_chunk(theirs, "new-receipt", receipt)
        with pytest.raises(ConflictError, match="not found"):
            store.finalize_workspace_migration(theirs, finalize)
        assert store.get_workspace_migration_session(mine)["version"] == 2


def test_separate_sqlite_owners_can_create_the_same_local_id(tmp_path):
    alice = CharactersRAGDB(tmp_path / "alice.db", client_id="1")
    bob = CharactersRAGDB(tmp_path / "bob.db", client_id="2")
    try:
        before = alice.workspace_store.upsert_workspace("local-id", "Alice")
        created = bob.workspace_store.upsert_workspace("local-id", "Bob")
        assert created["name"] == "Bob"  # nosec B101 - pytest separate-file create oracle.
        assert alice.workspace_store.get_workspace("local-id") == before  # nosec B101 - pytest owner preservation oracle.
        assert bob.workspace_store.upsert_workspace("local-id", "Bob") == created  # nosec B101 - pytest idempotent create oracle.
    finally:
        alice.close_all_connections()
        bob.close_all_connections()


def test_visible_create_race_returns_existing_workspace(tmp_path, monkeypatch):
    db = CharactersRAGDB(tmp_path / "race.db", client_id="1")
    try:
        before = db.workspace_store.upsert_workspace("raced-id", "Existing")
        original = db.workspace_store.get_workspace
        reads = 0

        def first_read_misses(workspace_id, **kwargs):
            nonlocal reads
            reads += 1
            return None if reads == 1 else original(workspace_id, **kwargs)

        monkeypatch.setattr(db.workspace_store, "get_workspace", first_read_misses)
        assert db.workspace_store.upsert_workspace("raced-id", "Losing insert") == before  # nosec B101 - pytest real unique-insert race recovery oracle.
    finally:
        db.close_all_connections()


def test_deleted_workspace_id_remains_a_conflict(tmp_path):
    db = CharactersRAGDB(tmp_path / "deleted.db", client_id="1")
    try:
        before = db.workspace_store.upsert_workspace("deleted-id", "Original")
        db.workspace_store.delete_workspace(before["id"], expected_version=before["version"])
        with pytest.raises(ConflictError):
            db.workspace_store.upsert_workspace("deleted-id", "Replacement")
    finally:
        db.close_all_connections()
