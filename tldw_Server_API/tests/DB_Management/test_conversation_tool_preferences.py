"""Owned committed preference reads on disposable ChaCha storage."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from sqlite3 import IntegrityError

import pytest
from psycopg import sql
from psycopg.errors import CheckViolation

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_schema import (
    conversation_tool_preference_schema,
)
from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_store import _PG_CONVERSATION_EPOCH_WHEN
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.DB_Backups import backup_sqlite_database_file
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.MCP_unified.modules.registry import WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.Persona.policy_evaluator import WorkspaceToolDecision
from tldw_Server_API.app.core.Workspaces.conversation_tool_admission import capture_conversation_tool_disables
from tldw_Server_API.app.core.Workspaces.conversation_tool_preference_reader import read_conversation_tool_disables
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime as migrated_runtime

pytestmark = pytest.mark.integration

_OWNER = "101"
_CHAT = "owned-conversation"
_WORKSPACE = "actual"
_DENIES = '["notes.search"]'
_INSERT = """
    INSERT INTO conversation_tool_preferences
        (conversation_id, owner_id, source_incarnation_id, revision, disabled_names_json)
    VALUES (?, ?, ?, ?, ?)
"""


@dataclass
class _Target:
    db: CharactersRAGDB
    scope: ConversationScopeRevision
    admin: DatabaseBackend | None

    def install(self) -> None:
        with self.db.transaction() as conn:
            for statement in conversation_tool_preference_schema(postgres=self.admin is not None):
                conn.execute(statement)
        self.db.close_connection()

    def edit(self, sql: str, *params: object) -> None:
        # Mutations belong only to the fixture. PostgreSQL's reader has no write policy.
        if self.admin is None:
            with self.db.transaction() as conn:
                conn.execute(sql, params)
        else:
            with self.admin.transaction() as conn:
                conn.execute(sql.replace("?", "%s"), params)

    def seed(self, payload: str | None = None) -> None:
        self.edit(_INSERT, self.scope.conversation_id, self.scope.owner_id, self.scope.source_incarnation_id, 1, payload)

    def change(self, payload: str | None) -> None:
        self.edit(
            "UPDATE conversation_tool_preferences SET revision = revision + 1, disabled_names_json = ? "
            "WHERE conversation_id = ?",
            payload,
            self.scope.conversation_id,
        )

    def read(self):
        return read_conversation_tool_disables(self.db, scope=self.scope)


@pytest.fixture(params=["sqlite", "postgres"])
def target(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_Target]:
    admin = None
    path = tmp_path / "preference.db"
    # The PostgreSQL fixture carries its own scope through teardown; enter ours after it.
    runtime = request.getfixturevalue("migrated_runtime") if request.param == "postgres-runtime" else None
    with scoped_context(user_id=int(_OWNER)):
        if request.param == "postgres":
            backend = request.getfixturevalue("pg_restricted_backend")
            admin = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        elif runtime is not None:
            backend, admin = runtime.backend, runtime.admin
            owner = DatabaseBackendFactory.create_backend(runtime.owner.config)
            try:
                with owner.transaction() as conn:
                    for statement in conversation_tool_preference_schema(postgres=True):
                        conn.execute(statement)
            finally:
                owner.get_pool().close_all()
            with admin.transaction() as conn:
                conn.execute(sql.SQL("GRANT SELECT ON public.conversation_tool_preferences TO {}").format(
                    sql.Identifier(runtime.role),
                ))
        else:
            backend = DatabaseBackendFactory.create_backend(
                DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)),
            )
        db = CharactersRAGDB(path, client_id=_OWNER, backend=backend)
        try:
            db.workspace_store.upsert_workspace(_WORKSPACE, "Owned")
            db.workspace_store.upsert_workspace("other", "Other")
            db.add_conversation({"id": _CHAT, "scope_type": "workspace", "workspace_id": _WORKSPACE})
            db.close_connection()
            scope = db.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
            assert scope is not None
            yield _Target(db, scope, admin)
        finally:
            if runtime is None:
                db.close_all_connections()
            else:
                db.close_connection()
            if request.param == "postgres" and admin is not None:
                admin.get_pool().close_all()


@pytest.fixture
def installed(target: _Target) -> _Target:
    target.install()
    return target


def _copy_unfenced_fixture_snapshot(snapshot: Path, target: Path) -> None:
    """Model a physical replacement outside the managed restore gate in a disposable test."""
    import sqlite3
    from contextlib import closing

    assert snapshot.parent == target.parent and snapshot.is_file() and target.is_file()
    with (
        closing(sqlite3.connect(f"{snapshot.as_uri()}?mode=ro", uri=True, timeout=0.5)) as source,
        closing(sqlite3.connect(f"{target.as_uri()}?mode=rw", uri=True, timeout=0.5)) as destination,
    ):
        source.backup(destination)


def test_committed_preference_reader_refuses_missing_schema_without_refresh(
    target: _Target, monkeypatch: pytest.MonkeyPatch,
):
    def unexpected_backend_refresh(_db):
        pytest.fail("the committed reader cannot access the refresh-capable backend property")

    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "backend", property(unexpected_backend_refresh))
        assert target.read() is None


def test_missing_slot_is_not_a_verified_reset(installed: _Target):
    assert installed.read() is None
    installed.seed()
    empty = installed.read()
    assert empty is not None and empty.disabled_names == frozenset()


def test_reset_never_reuses_prior_values_or_admission_evidence(installed: _Target):
    installed.seed()
    reads = [installed.read()]
    for payload in (_DENIES, None, None, _DENIES):
        installed.change(payload)
        reads.append(installed.read())
    assert all(read is not None for read in reads)
    initial, first_choice, reset, repeated_reset, repeated_choice = reads
    assert initial.disabled_names == reset.disabled_names == repeated_reset.disabled_names == frozenset()
    assert first_choice.disabled_names == repeated_choice.disabled_names == frozenset({"notes.search"})
    assert len({read.revision for read in reads}) == len(reads)

    definitions = {"notes.search": WorkspaceToolDefinitionRevision("2" * 32, "a" * 64)}
    for old, current in ((initial, reset), (reset, repeated_reset), (first_choice, repeated_choice)):
        assert capture_conversation_tool_disables(
            scope=installed.scope, observed=old, current=current, observed_definitions=definitions,
            current_definitions=definitions,
        ) is None
    assert capture_conversation_tool_disables(
        scope=installed.scope, observed=repeated_choice, current=installed.read(),
        observed_definitions=definitions, current_definitions=definitions,
    ) is not None


@pytest.mark.parametrize("target", ["sqlite"], indirect=True)
def test_whole_sqlite_restore_replays_row_local_preference_inputs(installed: _Target, tmp_path: Path):
    """Observe restored inputs without treating a file restore as an admission lifetime."""
    db = installed.db
    path = db.db_path
    assert path == tmp_path / "preference.db" and path.is_file()
    definitions = {"notes.search": WorkspaceToolDefinitionRevision("2" * 32, "a" * 64)}
    policy = {"notes.search": WorkspaceToolDecision("ask", 2, True)}

    installed.seed()
    before = installed.read()
    assert before is not None and before.disabled_names == frozenset()
    frozen = capture_conversation_tool_disables(
        scope=before.scope, observed=before, current=before,
        observed_definitions=definitions, current_definitions=definitions,
    )
    assert frozen is not None
    assert frozen.project(scope=before.scope, definitions=definitions, decisions=policy) == policy
    backup = backup_sqlite_database_file(path, tmp_path / "before-scope-change.db")

    installed.change(_DENIES)
    restricted = installed.read()
    assert restricted is not None and restricted.disabled_names == frozenset({"notes.search"})
    assert restricted.revision != before.revision
    assert capture_conversation_tool_disables(
        scope=before.scope, observed=before, current=restricted,
        observed_definitions=definitions, current_definitions=definitions,
    ) is None
    installed.edit("UPDATE conversations SET workspace_id = ? WHERE id = ?", "other", _CHAT)
    moved = db.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
    assert moved is not None and moved.workspace_id == "other" and moved.scope_epoch > before.scope.scope_epoch
    assert installed.read() is None
    assert frozen.project(scope=moved, definitions=definitions, decisions=policy) is None
    db.close_all_connections()

    _copy_unfenced_fixture_snapshot(backup, path)
    restored = CharactersRAGDB(
        path, client_id=_OWNER, require_existing_sqlite=True,
        backend=DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)),
        ),
    )
    try:
        restored_scope = restored.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
        assert restored_scope is not None and restored_scope == before.scope
        reread = read_conversation_tool_disables(restored, scope=restored_scope)
        # Equal row-local evidence still needs an independently enforced restore boundary.
        assert reread == before
    finally:
        restored.close_all_connections()


def test_same_revision_rewind_cannot_erase_reset(installed: _Target):
    installed.seed(_DENIES)
    installed.change(None)
    reset = installed.read()
    assert reset is not None
    error = IntegrityError if installed.admin is None else CheckViolation
    with pytest.raises(error, match="Invalid conversation tool preference revision"):
        installed.edit("UPDATE conversation_tool_preferences SET disabled_names_json = ? WHERE conversation_id = ?", _DENIES, _CHAT)
    with pytest.raises(error, match="Invalid conversation tool preference revision"):
        installed.edit("UPDATE conversation_tool_preferences SET revision = 1 WHERE conversation_id = ?", _CHAT)
    assert installed.read() == reset


def test_live_parent_slot_can_neither_be_deleted_nor_replaced(installed: _Target):
    installed.seed(_DENIES)
    installed.change(None)
    reset = installed.read()
    assert reset is not None
    error = IntegrityError if installed.admin is None else CheckViolation
    with pytest.raises(error, match="Reset must retain"):
        installed.edit("DELETE FROM conversation_tool_preferences WHERE conversation_id = ?", _CHAT)
    if installed.admin is None:
        with pytest.raises(IntegrityError, match="Invalid conversation tool preference insert"):
            installed.edit(_INSERT.replace("INSERT INTO", "INSERT OR REPLACE INTO"),
                           _CHAT, _OWNER, installed.scope.source_incarnation_id, 1, _DENIES)
    assert installed.read() == reset


def test_slot_has_only_the_conversation_key_and_resets_are_local(installed: _Target):
    if installed.admin is None:
        with installed.db.transaction() as conn:
            row = conn.execute(
                "SELECT wr FROM pragma_table_list WHERE schema = 'main' AND name = 'conversation_tool_preferences'"
            ).fetchone()
            assert row["wr"] == 1, "the preference slot must have no implicit SQLite row key"

    installed.db.add_conversation({"id": "another-owned", "scope_type": "workspace", "workspace_id": _WORKSPACE})
    installed.db.close_connection()
    scope = installed.db.conversation_store.get_scope_revision("another-owned", owner_id=_OWNER)
    assert scope is not None
    another = replace(installed, scope=scope)
    installed.seed(_DENIES)
    another.seed()
    observed = another.read()
    assert observed is not None
    installed.change(None)
    assert another.read() == observed


def test_parent_purge_and_recreation_use_distinct_incarnation(installed: _Target):
    installed.seed(_DENIES)
    before = installed.read()
    assert before is not None
    installed.edit("DELETE FROM conversations WHERE id = ? AND client_id = ?", _CHAT, _OWNER)
    assert installed.read() is None
    installed.db.add_conversation({"id": _CHAT, "scope_type": "workspace", "workspace_id": _WORKSPACE})
    installed.db.close_connection()
    new_scope = installed.db.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
    assert new_scope is not None and new_scope.source_incarnation_id != installed.scope.source_incarnation_id
    fresh = replace(installed, scope=new_scope)
    fresh.seed(_DENIES)
    after = fresh.read()
    assert after is not None and before.revision != after.revision
    assert installed.read() is None


def _physical_preference_ids(target: _Target) -> set[str]:
    # A missing join result alone cannot prove the cascade removed the actual row.
    if target.admin is None:
        with target.db.transaction() as conn:
            rows = conn.execute("SELECT conversation_id FROM conversation_tool_preferences").fetchall()
    else:
        with target.admin.transaction() as conn:
            rows = conn.execute("SELECT conversation_id FROM public.conversation_tool_preferences").fetchall()
    return {row["conversation_id"] for row in rows}


@pytest.fixture
def unchanged_content_scope() -> Iterator[None]:
    with scoped_context(user_id=None) as original:
        yield
        assert get_scope() is original


def _prepare_lifecycle_target(target: _Target) -> None:
    """Require FK enforcement or the existing non-owner PostgreSQL writer."""
    db = target.db
    if target.admin is None:
        target.install()
        assert db.get_connection().execute("PRAGMA foreign_keys").fetchone()[0] == 1
    else:
        with db.transaction() as conn:
            flags = conn.execute(
                "SELECT current_user, pg_catalog.current_setting('app.current_user_id', true) AS owner_id, "
                "has_table_privilege('public.conversation_tool_preferences', 'SELECT') AS can_read, "
                "(has_table_privilege('public.conversation_tool_preferences', "
                "'INSERT, UPDATE, DELETE, TRUNCATE') OR "
                "has_any_column_privilege('public.conversation_tool_preferences', 'INSERT, UPDATE')) AS can_write"
            ).fetchone()
        assert flags["current_user"] == db.backend.config.pg_user
        assert flags["owner_id"] == _OWNER and flags["can_read"] and not flags["can_write"]


def _seed_workspace_preference(target: _Target, chat_id: str, workspace_id: str) -> _Target:
    target.db.add_conversation({"id": chat_id, "scope_type": "workspace", "workspace_id": workspace_id})
    target.db.close_connection()
    scope = target.db.conversation_store.get_scope_revision(chat_id, owner_id=_OWNER)
    assert scope is not None
    preference = replace(target, scope=scope)
    preference.seed(_DENIES)
    return preference


@pytest.mark.parametrize("target", ["sqlite", "postgres-runtime"], indirect=True)
def test_application_trash_restore_and_purge_preserve_owned_preference_lifecycle(
    unchanged_content_scope: None, target: _Target,
):
    db = target.db
    _prepare_lifecycle_target(target)
    target.seed(_DENIES)
    before = target.read()
    assert before is not None

    neighbor_id = "neighbor-owned"
    neighbor = _seed_workspace_preference(target, neighbor_id, _WORKSPACE)
    neighbor_before = neighbor.read()
    assert neighbor_before is not None

    with db.transaction():
        version = db.get_conversation_by_id(_CHAT)["version"]
    assert db.soft_delete_conversation(_CHAT, version)
    with db.transaction():
        trashed = db.get_conversation_by_id(_CHAT, include_deleted=True)
    assert trashed is not None and trashed["deleted"]
    trashed_scope = replace(target.scope, scope_epoch=trashed["scope_epoch"])
    assert trashed_scope.scope_epoch > target.scope.scope_epoch
    assert replace(target, scope=trashed_scope).read() is None
    assert _physical_preference_ids(target) == {_CHAT, neighbor_id}

    assert db.restore_conversation(_CHAT, version + 1)
    restored_scope = db.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
    assert restored_scope is not None
    assert restored_scope.source_incarnation_id == target.scope.source_incarnation_id
    assert restored_scope.scope_epoch > trashed_scope.scope_epoch
    assert target.read() is None
    restored = replace(target, scope=restored_scope).read()
    assert restored is not None
    assert restored.disabled_names == before.disabled_names and restored.revision == before.revision

    assert db.soft_delete_conversation(_CHAT, version + 2)
    assert db.hard_delete_conversation(_CHAT)
    assert _physical_preference_ids(target) == {neighbor_id}
    assert neighbor.read() == neighbor_before
    assert not db.hard_delete_conversation(_CHAT)

    db.add_conversation({"id": _CHAT, "scope_type": "workspace", "workspace_id": _WORKSPACE})
    db.close_connection()
    fresh_scope = db.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
    assert fresh_scope is not None
    assert fresh_scope.source_incarnation_id != restored_scope.source_incarnation_id
    fresh = replace(target, scope=fresh_scope)
    assert fresh.read() is None
    fresh.seed(_DENIES)
    current = fresh.read()
    assert current is not None and current.revision != before.revision
    assert target.read() is None


@pytest.mark.parametrize("target", ["sqlite", "postgres-runtime"], indirect=True)
def test_workspace_hard_delete_purges_live_and_trashed_chat_preferences_only_in_scope(
    unchanged_content_scope: None, target: _Target,
):
    db = target.db
    _prepare_lifecycle_target(target)
    target.seed(_DENIES)
    trashed_id = "already-trashed"
    neighbor_id = "in-other-workspace"
    _seed_workspace_preference(target, trashed_id, _WORKSPACE)
    neighbor = _seed_workspace_preference(target, neighbor_id, "other")
    assert db.soft_delete_conversation(trashed_id, 1)
    with db.transaction():
        trashed = db.get_conversation_by_id(trashed_id, include_deleted=True)
        assert trashed is not None and trashed["deleted"]
    neighbor_before = neighbor.read()
    assert neighbor_before is not None and target.read() is not None
    assert _physical_preference_ids(target) == {_CHAT, trashed_id, neighbor_id}

    db.workspace_store.hard_delete_workspace(_WORKSPACE)
    db.close_connection()

    assert _physical_preference_ids(target) == {neighbor_id}
    assert neighbor.read() == neighbor_before
    with db.transaction():
        assert db.workspace_store.get_workspace(_WORKSPACE, include_deleted=True) is None
        assert db.workspace_store.get_workspace("other") is not None
        assert db.get_conversation_by_id(_CHAT, include_deleted=True) is None
        assert db.get_conversation_by_id(trashed_id, include_deleted=True) is None


def test_different_owner_or_scope_epoch_cannot_read_old_slot(installed: _Target):
    installed.seed(_DENIES)
    before = installed.read()
    assert before is not None
    assert read_conversation_tool_disables(installed.db, scope=replace(installed.scope, owner_id="202")) is None
    if installed.admin is not None:
        with scoped_context(user_id=202), installed.db.backend.transaction() as conn:
            assert conn.execute("SELECT revision FROM public.conversation_tool_preferences").fetchone() is None

    for workspace_id in ("other", _WORKSPACE):
        installed.edit("UPDATE conversations SET workspace_id = ? WHERE id = ?", workspace_id, _CHAT)
        assert installed.read() is None
    current = installed.db.conversation_store.get_scope_revision(_CHAT, owner_id=_OWNER)
    assert current is not None and current.workspace_id == _WORKSPACE
    observed = read_conversation_tool_disables(installed.db, scope=current)
    assert observed is not None and observed.revision == before.revision


@pytest.mark.parametrize("payload", ["{", '"notes.search"', '["notes.search", "notes.search"]', '["notes_search"]', "[true]"])
def test_malformed_payload_is_not_verified_absence(installed: _Target, payload: str):
    installed.seed(payload)
    assert installed.read() is None


def test_same_named_but_altered_guard_refuses_evidence(installed: _Target):
    installed.seed(_DENIES)
    assert installed.read() is not None
    if installed.admin is None:
        installed.edit("DROP TRIGGER conversation_tool_preference_update")
        installed.edit(
            "CREATE TRIGGER conversation_tool_preference_update BEFORE UPDATE ON conversation_tool_preferences "
            "BEGIN SELECT 1; END",
        )
    else:
        installed.edit(
            "CREATE OR REPLACE FUNCTION public.guard_conversation_tool_preference_revision() "
            "RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END; $$",
        )
    assert installed.read() is None


@pytest.mark.parametrize("guard", ["epoch", "incarnation"])
def test_parent_guard_contract_must_match(installed: _Target, guard: str):
    installed.seed(_DENIES)
    assert installed.read() is not None
    if installed.admin is None:
        if guard == "epoch":
            installed.edit("DROP TRIGGER conversation_scope_epoch_advance")
            installed.edit(
                "CREATE TRIGGER conversation_scope_epoch_advance BEFORE UPDATE ON conversations "
                "BEGIN SELECT RAISE(ABORT, 'revision guard maintenance'); END",
            )
        else:
            installed.edit("DROP TRIGGER conversation_incarnation_create")
    elif guard == "epoch":
        installed.edit(
            "CREATE OR REPLACE FUNCTION public.advance_conversation_scope_epoch() "
            "RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'revision guard maintenance'; END; $$",
        )
    else:
        installed.edit("ALTER TABLE public.conversations DISABLE TRIGGER conversation_incarnation_guard")
    assert installed.read() is None


@pytest.mark.parametrize("target", ["postgres"], indirect=True)
@pytest.mark.parametrize("change", ["additional", "different"])
def test_preference_read_refuses_unexpected_postgres_policy(installed: _Target, change: str):
    installed.seed(_DENIES)
    assert installed.read() is not None
    if change == "additional":
        installed.edit(
            "CREATE POLICY preference_restrictive ON public.conversation_tool_preferences "
            "AS RESTRICTIVE FOR SELECT USING (true)",
        )
    else:
        installed.edit(
            "ALTER POLICY conversation_tool_preferences_read_owner ON public.conversation_tool_preferences "
            "USING (owner_id = pg_catalog.current_setting('app.current_user_id', true) AND disabled_names_json IS NOT NULL)",
        )
    assert installed.read() is None


@pytest.mark.parametrize("target", ["postgres"], indirect=True)
def test_postgres_epoch_guard_proof_preserves_catalog_grouping(target: _Target):
    assert target.admin is not None
    with target.admin.transaction() as conn:
        predicate = conn.execute(
            """SELECT split_part(split_part(pg_catalog.pg_get_triggerdef(oid), ' WHEN ', 2),
                                 ' EXECUTE FUNCTION ', 1) AS predicate
               FROM pg_catalog.pg_trigger WHERE tgrelid = 'public.conversations'::pg_catalog.regclass
                 AND tgname = 'conversation_scope_epoch_advance'"""
        ).fetchone()["predicate"]
    assert predicate == _PG_CONVERSATION_EPOCH_WHEN, predicate


@pytest.mark.parametrize("target", ["postgres"], indirect=True)
def test_parent_trigger_predicate_only_drift_refuses_evidence(installed: _Target):
    installed.seed()
    assert installed.read() is not None
    # This alternate guard is stricter: it advances the epoch even on a no-op update.
    installed.edit("DROP TRIGGER conversation_scope_epoch_advance ON public.conversations")
    installed.edit(
        """CREATE TRIGGER conversation_scope_epoch_advance
           BEFORE UPDATE OF scope_type, workspace_id, client_id, deleted ON public.conversations
           FOR EACH ROW WHEN (true) EXECUTE FUNCTION public.advance_conversation_scope_epoch()"""
    )
    assert installed.read() is None


def test_preference_schema_bounds_bytes(installed: _Target):
    error = IntegrityError if installed.admin is None else CheckViolation
    with pytest.raises(error):
        installed.seed("\u00e9" * 256 + "a")
    if installed.admin is None:
        with pytest.raises(error):
            installed.seed("\0" + "a" * 512)
    assert installed.read() is None


@pytest.mark.parametrize("target", ["postgres"], indirect=True)
def test_read_bounds_legacy_payload_before_fetch(installed: _Target, monkeypatch: pytest.MonkeyPatch):
    # Model a historical fixture with a wider storage limit, not a production schema upgrade.
    installed.edit(
        "ALTER TABLE public.conversation_tool_preferences "
        "DROP CONSTRAINT conversation_tool_preferences_disabled_names_json_check",
    )
    installed.seed(" " * 512 + "[]")
    committed_read = installed.db.ctx.read_committed_revision_row

    def check_rows(*args, **kwargs):
        row = committed_read(*args, **kwargs)
        assert row is None, "the SELECT should not return an oversized preference"
        return row

    monkeypatch.setattr(installed.db.ctx, "read_committed_revision_row", check_rows)
    assert installed.read() is None


def test_caller_transaction_is_not_a_committed_preference_reader(installed: _Target):
    installed.seed(_DENIES)
    preceding = installed.read()
    assert preceding is not None
    with installed.db.transaction():
        assert installed.read() is None
    assert installed.read() == preceding
