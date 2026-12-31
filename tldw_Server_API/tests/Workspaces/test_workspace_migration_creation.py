"""A migration owns its workspace changes only after winning the session claim."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.tests.Workspaces.test_workspace_migration_api import (
    _session_payload,
)
from tldw_Server_API.tests.Workspaces.test_workspace_migration_api import (
    workspace_client as workspace_client,
)
from tldw_Server_API.tests.Workspaces.test_workspace_migration_api import (
    workspace_fastapi_app as workspace_fastapi_app,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def db(tmp_path, request):
    backend = (
        request.getfixturevalue("pg_restricted_backend")
        if getattr(request, "param", "sqlite") == "postgresql"
        else None
    )
    database = CharactersRAGDB(tmp_path / "claim.db", client_id="1", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()


@pytest.mark.parametrize("existing_target", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize("caller_transaction", [False, True], ids=["standalone", "nested"])
def test_failed_session_insert_undoes_target_after_reopening(db, tmp_path, existing_target, caller_transaction):
    target = "target"
    original = (
        db.workspace_store.upsert_workspace(target, "Original", study_materials_policy="general")
        if existing_target
        else None
    )
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER refuse_session AFTER INSERT ON workspace_migration_sessions "
            "BEGIN SELECT RAISE(ABORT, 'injected session failure'); END"
        )

    payload = _session_payload(target_workspace_id=target)
    if caller_transaction:
        with db.transaction():
            db.workspace_store.upsert_workspace("outer", "Caller work")
            with pytest.raises(CharactersRAGDBError, match="Failed to create workspace migration"):
                db.workspace_store.upsert_workspace_migration_session(payload)
    else:
        with pytest.raises(CharactersRAGDBError, match="Failed to create workspace migration"):
            db.workspace_store.upsert_workspace_migration_session(payload)

    observer = CharactersRAGDB(tmp_path / "claim.db", client_id="1")
    try:
        assert observer.workspace_store.get_workspace(target) == original
        assert observer.workspace_store.get_workspace_migration_session(payload["id"]) is None
        assert bool(observer.workspace_store.get_workspace("outer")) == caller_transaction
    finally:
        observer.close_all_connections()


def test_successful_nested_claim_rolls_back_with_its_caller(db):
    with pytest.raises(RuntimeError, match="abort caller"):
        with db.transaction():
            row, created = db.workspace_store.upsert_workspace_migration_session(_session_payload())
            assert created and row["target_workspace_id"] == "rw-import-1"
            raise RuntimeError("abort caller")
    assert db.workspace_store.get_workspace_migration_session("mig-1") is None
    assert db.workspace_store.get_workspace("rw-import-1") is None


@pytest.mark.parametrize(
    "second_id,second_key,identical",
    [("other", "same-key", False), ("same", "other-key", False), ("same", "same-key", True)],
    ids=["key-collision", "id-collision", "matching-replay"],
)
@pytest.mark.parametrize("db", ["sqlite", "postgresql"], indirect=True)
def test_competing_claims_only_change_the_winning_target(
    db, workspace_client, monkeypatch, second_id, second_key, identical
):
    barrier = Barrier(2, timeout=10)
    payloads = [
        _session_payload(id="same", idempotency_key="same-key", target_workspace_id="left"),
        _session_payload(id=second_id, idempotency_key=second_key, target_workspace_id="right"),
    ]

    if db.backend.backend_type.value == "postgresql":
        # Both independent transactions pass their replay checks before either
        # requests its distinct target. PostgreSQL must arbitrate the INSERTs.
        upsert = db.workspace_store.upsert_workspace
        ready_to_write = Barrier(2, timeout=10)

        def wait_for_competitor(*args, **kwargs):
            ready_to_write.wait()
            return upsert(*args, **kwargs)

        monkeypatch.setattr(db.workspace_store, "upsert_workspace", wait_for_competitor)

    def claim(payload):
        barrier.wait()
        # An independent portal per request lets both synchronous stores run
        # concurrently even though the mounted endpoint itself is async.
        with TestClient(workspace_client.app) as client:
            response = client.post("/api/v1/workspaces/migrations", json=payload)
            return response.status_code, response.json().get("target_workspace_id")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, payloads))
    assert sorted(status for status, _ in results) == ([200, 201] if identical else [201, 409])
    winner = next(target for status, target in results if status == 201)
    assert [row["id"] for row in db.workspace_store.list_workspaces()] == [winner]
    assert [row["target_workspace_id"] for row in db.workspace_store.list_workspace_migration_sessions()] == [winner]
    if identical:
        assert all(target == winner for _, target in results)


def test_matching_retry_keeps_original_workspace_and_current_receipts(db):
    payload = _session_payload()
    store = db.workspace_store
    row, _ = store.upsert_workspace_migration_session(payload)
    receipt = store.add_workspace_migration_chunk(row["id"], "chunk-1", payload["declared_chunks"][0])
    before = store.get_workspace(row["target_workspace_id"])

    replay, created = store.upsert_workspace_migration_session(
        {**payload, "target_workspace_id": "unused", "diagnostics": object()}
    )

    assert created is False
    assert replay["_chunks"] == [receipt]
    assert store.get_workspace("unused") is None
    assert store.get_workspace(row["target_workspace_id"]) == before


@pytest.mark.parametrize("db", ["postgresql"], indirect=True)
def test_postgres_claim_respects_raw_caller_transaction(db):
    connection = db.get_connection()
    # A plain read would not do: a transaction that only read is not the caller's (TASK-17739).
    connection.execute("BEGIN")
    assert connection.in_transaction
    store = db.workspace_store
    _, created = store.upsert_workspace_migration_session(_session_payload())
    assert created and connection.in_transaction

    connection.rollback()

    assert store.get_workspace_migration_session("mig-1") is None
    assert store.get_workspace("rw-import-1") is None
    connection.rollback()
    _, created = store.upsert_workspace_migration_session(_session_payload())
    assert created and not connection.in_transaction


@pytest.mark.parametrize("conflicting", [False, True], ids=["matching", "different-id"])
def test_late_collision_undoes_losing_workspace_and_reloads_winner(db, monkeypatch, conflicting):
    store = db.workspace_store
    payload = _session_payload()
    winner, _ = store.upsert_workspace_migration_session(payload)
    receipted = store.add_workspace_migration_chunk(winner["id"], "chunk-1", payload["declared_chunks"][0])
    # Model the initial snapshot before the competing commit. All INSERTs,
    # constraint failures, rollbacks, and reads of the winner use real SQLite.
    for name in ("_get_workspace_migration_session_by_idempotency_key", "get_workspace_migration_session"):
        original = getattr(store, name)
        first = iter([True])

        def first_read_misses(identifier, original=original, first=first):
            return None if next(first, False) else original(identifier)

        monkeypatch.setattr(store, name, first_read_misses)

    loser = {**payload, "id": "different" if conflicting else winner["id"], "target_workspace_id": "losing-target"}
    with db.transaction():
        if conflicting:
            with pytest.raises(ConflictError):
                store.upsert_workspace_migration_session(loser)
        else:
            replay, created = store.upsert_workspace_migration_session(loser)
            assert not created and replay["_chunks"] == [receipted]
        store.upsert_workspace("keep", "Independent caller work")

    assert store.get_workspace("losing-target") is None
    assert store.get_workspace("keep") is not None


@pytest.mark.parametrize("db", ["sqlite", "postgresql"], indirect=True)
def test_owner_can_replay_after_soft_deleting_target(db):
    store = db.workspace_store
    payload = _session_payload()
    original, _ = store.upsert_workspace_migration_session(payload)
    target = store.get_workspace(original["target_workspace_id"])
    store.delete_workspace(target["id"], expected_version=target["version"])
    assert store.get_workspace(target["id"]) is None

    row, created = store.upsert_workspace_migration_session(payload)

    assert not created and row == original
    assert store.get_workspace(target["id"]) is None


def test_matching_claim_checks_stored_target_visibility(db, monkeypatch):
    store = db.workspace_store
    payload = _session_payload()
    store.upsert_workspace_migration_session(payload)
    visible = store.get_workspace

    def hide_stored_target(workspace_id, **kwargs):
        return None if workspace_id == payload["target_workspace_id"] else visible(workspace_id, **kwargs)

    monkeypatch.setattr(store, "get_workspace", hide_stored_target)
    with pytest.raises(NotFoundError, match="^Workspace not found$"):
        store.upsert_workspace_migration_session({**payload, "target_workspace_id": "replacement"})
    assert visible("replacement") is None


def test_restricted_postgres_claim_checks_the_winners_workspace_owner(pg_restricted_backend, tmp_path):
    owner = CharactersRAGDB(tmp_path / "owner.db", client_id="1", backend=pg_restricted_backend)
    other = CharactersRAGDB(tmp_path / "other.db", client_id="2", backend=pg_restricted_backend)
    try:
        payload = _session_payload()
        original, _ = owner.workspace_store.upsert_workspace_migration_session(payload)
        with pytest.raises(NotFoundError, match="^Workspace not found$"):
            other.workspace_store.upsert_workspace_migration_session({**payload, "target_workspace_id": "substitute"})
        assert other.workspace_store.get_workspace("substitute") is None
        assert owner.workspace_store.upsert_workspace_migration_session(payload) == (original, False)
    finally:
        owner.close_all_connections()
        other.close_all_connections()


@pytest.mark.parametrize("db", ["postgresql"], indirect=True)
def test_postgres_check_failure_keeps_caller_work_and_discards_new_target(db):
    store = db.workspace_store
    with db.transaction() as conn:
        conn.execute("ALTER TABLE workspace_migration_sessions ADD CHECK (id <> 'rejected')")
        store.upsert_workspace("caller", "Caller work")
        with pytest.raises(CharactersRAGDBError, match="Failed to create workspace migration"):
            store.upsert_workspace_migration_session(_session_payload(id="rejected"))
        assert conn.execute("SELECT 1").fetchone() is not None

    assert store.get_workspace("caller") is not None
    assert store.get_workspace("rw-import-1") is None
    assert store.get_workspace_migration_session("rejected") is None
