"""Exercise unbound Workspace evidence with the official storage backends."""

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, InputError
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration

OWNER = "workspace-owner"


@pytest.fixture(params=["sqlite", "postgres"])
def workspace_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[[], CharactersRAGDB]]:
    """Use an isolated database for each case, including historical reopen cases."""
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    opened: list[CharactersRAGDB] = []

    def create() -> CharactersRAGDB:
        backend = DatabaseBackendFactory.create_backend(config) if config else None
        db = CharactersRAGDB(tmp_path / "workspaces.db", client_id=OWNER, backend=backend)
        opened.append(db)
        return db

    try:
        yield create
    finally:
        for db in opened:
            db.close_all_connections()


def test_tool_binding_revision_requires_exact_owner_and_target(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    store = workspace_db().workspace_store
    created = store.upsert_workspace("first", "First")
    store.upsert_workspace("second", "Second")
    assert not {"tool_policy_profile_id", "tool_policy_profile_eligibility_epoch", "tool_policy_binding_revision"} & created.keys()

    observed = store.get_tool_binding_revision("first", owner_id=OWNER)
    assert observed is not None
    assert (observed.owner_id, observed.workspace_id) == (OWNER, "first")
    assert store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)
    assert not store.is_tool_binding_revision_current("second", observed, owner_id=OWNER)
    assert not store.is_tool_binding_revision_current("first", replace(observed, revision="forged"), owner_id=OWNER)
    assert not store.is_tool_binding_revision_current("first", None, owner_id=OWNER)
    assert store.get_tool_binding_revision("first", owner_id="foreign") is None
    assert store.get_tool_binding_revision("missing", owner_id=OWNER) is None
    assert store.get_tool_binding_revision(" first", owner_id=OWNER) is None


@pytest.mark.parametrize(
    "statement,away,back",
    [
        ("UPDATE workspaces SET client_id = ? WHERE id = ?", "foreign", OWNER),
        ("UPDATE workspaces SET archived = ? WHERE id = ?", True, False),
        ("UPDATE workspaces SET deleted = ? WHERE id = ?", True, False),
        ("UPDATE workspaces SET native_chat_admission_closed = ? WHERE id = ?", True, False),
        ("UPDATE workspaces SET system_operation_state = ? WHERE id = ?", "staged", None),
    ],
    ids=["owner", "archived", "deleted", "native-closed", "hidden"],
)
def test_workspace_authority_round_trip_does_not_revive_old_evidence(
    workspace_db: Callable[[], CharactersRAGDB], statement: str, away: object, back: object,
) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    observed = store.get_tool_binding_revision("first", owner_id=OWNER)
    assert observed is not None

    with db.transaction() as conn:
        conn.execute(statement, (away, "first"))
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is None

    with db.transaction() as conn:
        conn.execute(statement, (back, "first"))
    assert store.get_workspace("first")["version"] == 1  # Authority changed without a public version bump.
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is not None
    assert not store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)


def test_recreation_cannot_reuse_unbound_revision_at_same_public_version(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    store = workspace_db().workspace_store
    first = store.upsert_workspace("same-id", "First")
    observed = store.get_tool_binding_revision("same-id", owner_id=OWNER)
    assert observed is not None

    store.hard_delete_workspace("same-id")
    assert store.get_tool_binding_revision("same-id", owner_id=OWNER) is None
    replacement = store.upsert_workspace("same-id", "Second")
    assert replacement["version"] == first["version"]
    assert store.get_tool_binding_revision("same-id", owner_id=OWNER) is not None
    assert not store.is_tool_binding_revision_current("same-id", observed, owner_id=OWNER)


def test_metadata_and_persona_defaults_do_not_change_unbound_evidence(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    store = workspace_db().workspace_store
    store.upsert_workspace("first", "First")
    observed = store.get_tool_binding_revision("first", owner_id=OWNER)
    assert observed is not None

    defaults = {"assistant_kind": "persona", "assistant_id": "existing", "tool_policy_profile_id": None}
    store.update_workspace("first", {"name": "Updated", "assistant_defaults_json": defaults}, expected_version=1)
    assert store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)
    store.update_workspace("first", {"assistant_defaults_json": None, "archived": False}, expected_version=2)
    assert store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)


def test_unpinned_refreshable_backend_cannot_be_resolved_by_revision_read(
    workspace_db: Callable[[], CharactersRAGDB], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    observed = store.get_tool_binding_revision("first", owner_id=OWNER)
    assert observed is not None
    db.close_connection()

    def unexpected_refresh(**_kwargs: object) -> None:
        pytest.fail("Revision reads must not select or bootstrap a replacement backend")

    with monkeypatch.context() as refreshable:
        refreshable.setattr(db, "_uses_shared_content_backend", True)
        refreshable.setattr(db, "_resolve_backend", unexpected_refresh)
        assert store.get_tool_binding_revision("first", owner_id=OWNER) is None
        assert not store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)

    backend = db.backend
    with monkeypatch.context() as uninitialized:
        uninitialized.setattr(backend, "_pool", None)
        uninitialized.setattr(backend, "get_pool", unexpected_refresh)
        assert store.get_tool_binding_revision("first", owner_id=OWNER) is None


def test_companion_binding_fields_are_null_only(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    observed = store.get_tool_binding_revision("first", owner_id=OWNER)
    assert observed is not None
    with pytest.raises(InputError):
        store.update_workspace("first", {"tool_policy_profile_id": 4}, expected_version=1)

    for statement, value in (
        ("UPDATE workspaces SET tool_policy_profile_id = ? WHERE id = ?", 4),
        ("UPDATE workspaces SET tool_policy_profile_eligibility_epoch = ? WHERE id = ?", "non-null"),
    ):
        with pytest.raises((sqlite3.IntegrityError, DatabaseError, CharactersRAGDBError)), db.transaction() as conn:
            conn.execute(statement, (value, "first"))
    assert store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)


def test_binding_revision_fails_closed_in_transaction_and_without_guard(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    observed = store.get_tool_binding_revision("first", owner_id=OWNER)
    assert observed is not None

    with pytest.raises(RuntimeError, match="rollback membership change"), db.transaction() as conn:
        assert store.get_tool_binding_revision("first", owner_id=OWNER) is None
        conn.execute("UPDATE workspaces SET archived = ? WHERE id = ?", (True, "first"))
        raise RuntimeError("rollback membership change")
    assert store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)

    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute("ALTER TABLE workspaces DISABLE TRIGGER workspaces_tool_binding_revision_guard")
        else:
            conn.execute("DROP TRIGGER workspaces_tool_binding_revision_advance")
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is None
    assert not store.is_tool_binding_revision_current("first", observed, owner_id=OWNER)


def test_incomplete_same_named_guard_is_not_revision_authority(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is not None

    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute("DROP TRIGGER workspaces_tool_binding_revision_guard ON workspaces")
            conn.execute(
                "CREATE TRIGGER workspaces_tool_binding_revision_guard BEFORE INSERT OR UPDATE OF client_id ON workspaces "
                "FOR EACH ROW EXECUTE FUNCTION advance_workspace_tool_binding_revision()"
            )
        else:
            conn.execute("DROP TRIGGER workspaces_tool_binding_revision_advance")
            conn.execute(
                "CREATE TRIGGER workspaces_tool_binding_revision_advance AFTER UPDATE OF client_id ON workspaces "
                "BEGIN UPDATE workspaces SET tool_policy_binding_revision = lower(hex(randomblob(16))) WHERE id = NEW.id; END"
            )
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is None


@pytest.mark.parametrize("workspace_db", ["sqlite"], indirect=True)
def test_malformed_sqlite_lifecycle_flags_are_unavailable(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    with db.transaction() as conn:
        conn.execute("UPDATE workspaces SET archived = ? WHERE id = ?", ("true", "first"))
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is None


def test_postgres_one_slot_pool_unavailable_returns_no_revision(pg_database_config: DatabaseConfig) -> None:
    backend = PostgreSQLBackend(replace(pg_database_config, pool_size=1, pool_timeout=0.2))
    db = CharactersRAGDB(":memory:", client_id=OWNER, backend=backend)
    try:
        store = db.workspace_store
        store.upsert_workspace("first", "First")
        assert not db.get_connection().in_transaction
        assert store.get_tool_binding_revision("first", owner_id=OWNER) is None

        # The reader neither closes the caller's checkout nor keeps an extra checkout.
        assert not db.get_connection().in_transaction
        db.close_connection()
        assert store.get_tool_binding_revision("first", owner_id=OWNER) is not None
        assert store.get_tool_binding_revision("first", owner_id=OWNER) is not None
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


@pytest.mark.parametrize("workspace_db", ["postgres"], indirect=True)
def test_postgres_incomplete_trigger_function_is_not_authority(workspace_db: Callable[[], CharactersRAGDB]) -> None:
    db = workspace_db()
    store = db.workspace_store
    store.upsert_workspace("first", "First")
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is not None
    with db.transaction() as conn:
        conn.execute(
            "CREATE OR REPLACE FUNCTION advance_workspace_tool_binding_revision() RETURNS trigger "
            "LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END; $$"
        )
    assert store.get_tool_binding_revision("first", owner_id=OWNER) is None


def test_postgres_restricted_role_requires_current_owner_scope(pg_restricted_backend, monkeypatch: pytest.MonkeyPatch) -> None:
    db = CharactersRAGDB(":memory:", client_id="101", backend=pg_restricted_backend)
    try:
        store = db.workspace_store
        with scoped_context(user_id=101):
            store.upsert_workspace("first", "First")
        # This configured backend already has a real idle owned checkout. Do not refresh it.
        with monkeypatch.context() as refreshable:
            refreshable.setattr(db, "_uses_shared_content_backend", True)
            with scoped_context(user_id=101):
                observed = store.get_tool_binding_revision("first", owner_id="101")
                assert observed is not None
            with scoped_context(user_id=202):
                assert store.get_tool_binding_revision("first", owner_id="101") is None
            with scoped_context(user_id=101):
                assert store.is_tool_binding_revision_current("first", observed, owner_id="101")
    finally:
        db.close_all_connections()


@pytest.mark.parametrize(
    ("sqlite_version", "postgres_version"),
    [
        pytest.param(87, 93, id="older"),
        pytest.param(89, 95, id="pre-preview"),
        pytest.param(90, 96, id="scope-only"),
    ],
)
def test_old_workspace_migrates_unbound_and_reopen_preserves_revision(
    workspace_db: Callable[[], CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
    sqlite_version: int,
    postgres_version: int,
) -> None:
    def policy_ids(db: CharactersRAGDB) -> tuple[int, ...]:
        if db.backend_type != BackendType.POSTGRESQL:
            return ()
        rows = db.execute_query(
            "SELECT oid FROM pg_catalog.pg_policy WHERE polrelid = 'workspaces'::regclass ORDER BY oid",
            read_only=True,
        ).fetchall()
        assert rows
        return tuple(row["oid"] for row in rows)

    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", sqlite_version)
        historical.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", postgres_version)
        legacy = workspace_db()
    legacy.workspace_store.upsert_workspace("legacy", "Existing")
    assert legacy.workspace_store.get_tool_binding_revision("legacy", owner_id=OWNER) is None
    original_policies = policy_ids(legacy)

    upgraded = workspace_db()
    row = upgraded.workspace_store.get_workspace("legacy")
    assert row is not None and (row["name"], row["version"]) == ("Existing", 1)
    assert policy_ids(upgraded) == original_policies
    observed = upgraded.workspace_store.get_tool_binding_revision("legacy", owner_id=OWNER)
    assert observed is not None

    # The already-open legacy writer uses only the old row columns.
    with legacy.transaction() as conn:
        conn.execute("UPDATE workspaces SET archived = ? WHERE id = ?", (True, "legacy"))
    with legacy.transaction() as conn:
        conn.execute("UPDATE workspaces SET archived = ? WHERE id = ?", (False, "legacy"))
    assert not upgraded.workspace_store.is_tool_binding_revision_current("legacy", observed, owner_id=OWNER)
    current = upgraded.workspace_store.get_tool_binding_revision("legacy", owner_id=OWNER)
    assert current is not None

    upgraded.close_all_connections()
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", sqlite_version)
        historical.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", postgres_version)
        with pytest.raises(CharactersRAGDBError, match="newer than supported"):
            workspace_db()
    assert workspace_db().workspace_store.is_tool_binding_revision_current("legacy", current, owner_id=OWNER)
