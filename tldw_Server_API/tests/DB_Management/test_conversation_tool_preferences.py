"""Owned committed preference reads on disposable ChaCha storage."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from sqlite3 import IntegrityError

import pytest
from psycopg.errors import CheckViolation

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_schema import (
    conversation_tool_preference_schema,
)
from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_store import _PG_CONVERSATION_EPOCH_WHEN
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.MCP_unified.modules.registry import WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.Workspaces.conversation_tool_admission import capture_conversation_tool_disables
from tldw_Server_API.app.core.Workspaces.conversation_tool_preference_reader import read_conversation_tool_disables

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
    with scoped_context(user_id=int(_OWNER)):
        if request.param == "postgres":
            backend = request.getfixturevalue("pg_restricted_backend")
            admin = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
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
            db.close_all_connections()
            if admin is not None:
                admin.get_pool().close_all()


@pytest.fixture
def installed(target: _Target) -> _Target:
    target.install()
    return target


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
