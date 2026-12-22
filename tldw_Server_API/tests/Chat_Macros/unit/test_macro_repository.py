from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Barrier
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroStorageError
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.chacha import postgres_schema
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


@pytest.fixture()
def raw_db(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "macros.db"), client_id="test_client")
    try:
        yield db
    finally:
        db.close_connection()


@pytest.fixture()
def repo(raw_db):
    return ChatMacroRepository(raw_db)


def _schema_version(db: CharactersRAGDB) -> int:
    with db.transaction() as conn:
        row = conn.execute(
            "SELECT version FROM db_schema_version WHERE schema_name = ?",
            (CharactersRAGDB._SCHEMA_NAME,),
        ).fetchone()
    return int(row["version"])


def _table_names(db: CharactersRAGDB) -> set[str]:
    with db.transaction() as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row["name"] for row in rows}


def _index_names(db: CharactersRAGDB) -> set[str]:
    with db.transaction() as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
    return {row["name"] for row in rows}


def _index_sql(db: CharactersRAGDB, index_name: str) -> str:
    with db.transaction() as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (index_name,),
        ).fetchone()
    return row["sql"] if row is not None else ""


def test_concurrent_settings_mutations_preserve_all_updates(repo: ChatMacroRepository) -> None:
    """Concurrent first-use mutations cannot overwrite another writer's fields."""
    start = Barrier(4)

    def save_field(index: int) -> None:
        """Synchronize writers and close their thread-local connections."""
        try:
            start.wait(timeout=10)
            repo.update_settings("1", lambda current: {**current, f"field_{index}": index})
        finally:
            repo.db.close_connection()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save_field, range(4)))

    assert repo.get_settings("1") == {f"field_{index}": index for index in range(4)}


def test_failed_settings_mutation_rolls_back(repo: ChatMacroRepository) -> None:
    """Invalid settings never replace a previously committed settings document."""
    repo.save_settings("1", {"keep": True})

    def fail(current: dict[str, Any]) -> dict[str, Any]:
        """Simulate validation failing after the document is read under lock."""
        current["keep"] = False
        raise ValueError("invalid settings")

    with pytest.raises(ValueError, match="invalid settings"):
        repo.update_settings("1", fail)
    assert repo.get_settings("1") == {"keep": True}


def test_create_run_final_post_and_branch_round_trip(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    assert repo.get_run(run.run_id).macro_name == "wrapup"

    repo.store_final_output(run.run_id, final_output="Done", final_output_format="markdown")
    repo.mark_final_posted(
        run.run_id,
        final_message_id="msg-1",
        post_idempotency_key="macro:run:post",
    )
    saved = repo.get_run(run.run_id)
    assert saved.final_message_id == "msg-1"
    assert saved.final_output == "Done"
    assert saved.final_output_format == "markdown"
    assert saved.normalized_args == {}

    repo.upsert_branch(
        run.run_id,
        step_id="summary",
        label="Summary",
        status="completed",
        output_text="S",
    )
    branches = repo.list_branches(run.run_id)
    assert branches[0].output_text == "S"
    assert branches[0].label == "Summary"


def test_mark_final_posted_allows_same_post_idempotency_key_on_different_runs(repo):
    first = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    second = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )

    repo.mark_final_posted(
        first.run_id,
        final_message_id="msg-1",
        post_idempotency_key="macro:shared",
    )
    repo.mark_final_posted(
        second.run_id,
        final_message_id="msg-2",
        post_idempotency_key="macro:shared",
    )

    assert repo.get_run(first.run_id).final_message_id == "msg-1"
    assert repo.get_run(second.run_id).final_message_id == "msg-2"


def test_mark_final_posted_is_idempotent_for_same_run_key_and_message(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )

    posted = repo.mark_final_posted(
        run.run_id,
        final_message_id="msg-1",
        post_idempotency_key="macro:shared",
    )
    retried = repo.mark_final_posted(
        run.run_id,
        final_message_id="msg-1",
        post_idempotency_key="macro:shared",
    )

    assert posted.final_message_id == "msg-1"
    assert retried.final_message_id == "msg-1"
    assert retried.post_idempotency_key == "macro:shared"


def test_mark_final_posted_rejects_same_key_with_different_message(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )

    repo.mark_final_posted(
        run.run_id,
        final_message_id="msg-1",
        post_idempotency_key="macro:shared",
    )

    with pytest.raises(MacroStorageError, match="idempotency"):
        repo.mark_final_posted(
            run.run_id,
            final_message_id="msg-2",
            post_idempotency_key="macro:shared",
        )
    assert repo.get_run(run.run_id).final_message_id == "msg-1"


def test_mark_final_posted_rejects_different_key_after_posted(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )

    repo.mark_final_posted(
        run.run_id,
        final_message_id="msg-1",
        post_idempotency_key="macro:first",
    )

    with pytest.raises(MacroStorageError, match="already posted"):
        repo.mark_final_posted(
            run.run_id,
            final_message_id="msg-2",
            post_idempotency_key="macro:second",
        )
    assert repo.get_run(run.run_id).post_idempotency_key == "macro:first"


def test_request_cancel_records_timestamp_and_status(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )

    repo.request_cancel(run.run_id)

    saved = repo.get_run(run.run_id)
    assert saved.status == "cancel_requested"
    assert saved.cancel_requested_at is not None


def test_cancel_request_is_noop_for_terminal_runs(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    repo.update_run_status(run.run_id, status="completed")

    cancelled = repo.request_cancel(run.run_id)

    assert cancelled.status == "completed"
    assert cancelled.cancel_requested_at is None


def test_cancel_requested_run_cannot_be_started_or_completed(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    repo.request_cancel(run.run_id)

    assert repo.update_run_status(run.run_id, status="running").status == "cancel_requested"
    assert repo.update_run_status(run.run_id, status="completed").status == "cancel_requested"
    assert repo.update_run_status(run.run_id, status="cancelled").status == "cancelled"


def test_terminal_run_cannot_be_changed_to_cancel_requested(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    repo.update_run_status(run.run_id, status="completed")

    saved = repo.request_cancel(run.run_id)

    assert saved.status == "completed"
    assert saved.cancel_requested_at is None


def test_final_post_cannot_be_reassigned(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    repo.mark_final_posted(
        run.run_id,
        final_message_id="message-1",
        post_idempotency_key="post-1",
    )

    with pytest.raises(MacroStorageError, match="different idempotency key"):
        repo.mark_final_posted(
            run.run_id,
            final_message_id="message-2",
            post_idempotency_key="post-2",
        )


def test_ensure_ready_wraps_database_errors(raw_db, monkeypatch: pytest.MonkeyPatch):
    repo = ChatMacroRepository(raw_db)

    @contextmanager
    def failing_transaction():
        raise sqlite3.OperationalError("database is locked")
        yield

    monkeypatch.setattr(raw_db, "transaction", failing_transaction)

    with pytest.raises(MacroStorageError, match="chat macro tables") as exc_info:
        repo.ensure_ready()

    assert isinstance(exc_info.value.__cause__, sqlite3.OperationalError)


def test_registry_settings_and_status_methods(repo):
    repo.ensure_ready()

    entry = repo.upsert_registry_entry(
        user_id="1",
        name="Wrap Up",
        command="wrapup",
        description="Summarize current work.",
        enabled=True,
        source="builtin",
        builtin_version=1,
        schema_version=1,
        digest="abc123",
        validation_status="valid",
        validation_error=None,
    )
    assert entry["command"] == "wrapup"
    assert repo.list_registry_entries("1")[0]["digest"] == "abc123"

    assert repo.get_settings("1") == {}
    repo.save_settings("1", {"output_profiles": [{"name": "brief"}]})
    assert repo.get_settings("1") == {"output_profiles": [{"name": "brief"}]}

    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={"mode": "foreground"},
    )
    repo.update_run_status(run.run_id, status="running", error_code=None, error_message=None)
    saved = repo.get_run(run.run_id)
    assert saved.status == "running"
    assert saved.normalized_args == {"mode": "foreground"}


def test_fresh_db_creates_chat_macro_tables_and_indexes(raw_db):
    assert _schema_version(raw_db) == CharactersRAGDB._CURRENT_SCHEMA_VERSION
    assert {
        "chat_macro_registry",
        "chat_macro_settings",
        "chat_macro_runs",
        "chat_macro_run_branches",
    }.issubset(_table_names(raw_db))
    assert {
        "idx_chat_macro_registry_user_command",
        "idx_chat_macro_runs_user_status_created",
        "idx_chat_macro_runs_run_post_idempotency_key_unique",
        "idx_chat_macro_run_branches_run_step",
    }.issubset(_index_names(raw_db))
    index_sql = _index_sql(raw_db, "idx_chat_macro_runs_run_post_idempotency_key_unique")
    assert "run_id, post_idempotency_key" in index_sql


def test_current_schema_self_heals_missing_chat_macro_tables(tmp_path):
    db_path = tmp_path / "drifted.db"
    db = CharactersRAGDB(str(db_path), client_id="test_client")
    db.close_connection()

    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS chat_macro_run_branches;
            DROP TABLE IF EXISTS chat_macro_runs;
            DROP TABLE IF EXISTS chat_macro_settings;
            DROP TABLE IF EXISTS chat_macro_registry;
            """
        )

    healed = CharactersRAGDB(str(db_path), client_id="test_client")
    try:
        assert _schema_version(healed) == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        assert "chat_macro_runs" in _table_names(healed)
        assert "idx_chat_macro_runs_run_post_idempotency_key_unique" in _index_names(healed)
    finally:
        healed.close_connection()


def test_postgres_chat_macro_schema_extension_contract_and_routing():
    script = getattr(CharactersRAGDB, "_CHAT_MACROS_SCHEMA_SQL", "")
    assert "CREATE TABLE IF NOT EXISTS chat_macro_registry" in script
    assert "CREATE TABLE IF NOT EXISTS chat_macro_settings" in script
    assert "CREATE TABLE IF NOT EXISTS chat_macro_runs" in script
    assert "CREATE TABLE IF NOT EXISTS chat_macro_run_branches" in script
    assert "CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_macro_runs_run_post_idempotency_key_unique" in script
    assert "ON chat_macro_runs(run_id, post_idempotency_key)" in script
    assert "WHERE post_idempotency_key IS NOT NULL" in script
    assert "UPDATE db_schema_version" not in script

    db = CharactersRAGDB(":memory:", client_id="test_client")
    try:
        postgres_script = "\n".join(postgres_schema._convert_sqlite_schema_to_postgres_statements(db.ctx, script))
    finally:
        db.close_connection()
    assert "TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP" in postgres_script
    assert "BOOLEAN NOT NULL DEFAULT FALSE" in postgres_script

    migration_steps = db._sqlite_linear_migration_steps()
    assert migration_steps[51].__name__ == "_migrate_from_v51_to_v52"


def test_row_mapping_normalizes_datetime_timestamps():
    now = datetime(2026, 7, 3, 12, 30, tzinfo=timezone.utc)

    run = ChatMacroRepository._map_run(
        {
            "run_id": "run-1",
            "user_id": "1",
            "macro_name": "wrapup",
            "macro_command": "wrapup",
            "normalized_args": "{}",
            "created_at": now,
            "started_at": now,
            "completed_at": now,
            "cancel_requested_at": now,
        }
    )
    branch = ChatMacroRepository._map_branch(
        {
            "branch_id": "branch-1",
            "run_id": "run-1",
            "step_id": "summary",
            "citations": "[]",
            "usage": "{}",
            "created_at": now,
            "completed_at": now,
        }
    )

    assert run.created_at == now.isoformat()
    assert run.cancel_requested_at == now.isoformat()
    assert branch.created_at == now.isoformat()
    assert branch.completed_at == now.isoformat()


def test_malformed_run_json_raises_macro_storage_error(repo):
    run = repo.create_run(
        user_id="1",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    with repo.db.transaction() as conn:
        conn.execute(
            "UPDATE chat_macro_runs SET normalized_args = ? WHERE run_id = ?",
            ("{bad", run.run_id),
        )

    with pytest.raises(MacroStorageError, match="normalized_args"):
        repo.get_run(run.run_id)


def test_upsert_branch_preserves_lifecycle_refs_and_monotonic_counters(repo):
    run = repo.create_run(
        user_id="7",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    created = repo.upsert_branch(
        run.run_id,
        branch_id="branch-1",
        step_id="branch-step",
        label="Alpha",
        status="running",
        acp_child_session_id="sess-origin",
        acp_root_session_id="sess-root",
        acp_latest_session_id="sess-latest",
        acp_active_receipt_id="rcpt-active",
        acp_cleanup_receipt_id="rcpt-cleanup",
        acp_generation=3,
        acp_history_revision=2,
        acp_history_status="saved",
        acp_runtime_status="active",
        retention_intent=True,
        retention_source="user",
        execution_strategy="acp_fork",
        fallback_reason="none",
        acp_history_expires_at="2026-10-27T00:00:00+00:00",
        retained=True,
    )
    assert created.acp_generation == 3
    assert created.acp_history_revision == 2

    updated = repo.upsert_branch(
        run.run_id,
        step_id="branch-step",
        label="Alpha done",
        status="completed",
        output_text="final output",
        acp_child_session_id="sess-later-child",
        acp_root_session_id="sess-later-root",
        acp_latest_session_id="sess-newer-latest",
        acp_generation=1,
        acp_history_revision=0,
    )
    assert updated.output_text == "final output"
    assert updated.status == "completed"
    # Explicit stale generation (1 < 3) must not regress origin or lifecycle columns.
    assert updated.acp_child_session_id == "sess-origin"
    assert updated.acp_root_session_id == "sess-root"
    assert updated.acp_latest_session_id == "sess-latest"
    assert updated.acp_active_receipt_id == "rcpt-active"
    assert updated.acp_cleanup_receipt_id == "rcpt-cleanup"
    assert updated.acp_generation == 3
    assert updated.acp_history_revision == 2
    assert updated.acp_history_status == "saved"
    assert updated.acp_runtime_status == "active"
    assert updated.retention_intent is True
    assert updated.retention_source == "user"
    assert updated.execution_strategy == "acp_fork"
    assert updated.fallback_reason == "none"
    assert updated.acp_history_expires_at == "2026-10-27T00:00:00+00:00"

    # Explicit non-regressing generation (3 == 3) advances acp_latest_session_id while preserving origin refs.
    advanced = repo.upsert_branch(
        run.run_id,
        step_id="branch-step",
        label="Alpha refreshed",
        status="completed",
        acp_latest_session_id="sess-newer-latest",
        acp_generation=3,
        acp_history_revision=2,
    )
    assert advanced.acp_child_session_id == "sess-origin"
    assert advanced.acp_root_session_id == "sess-root"
    assert advanced.acp_latest_session_id == "sess-newer-latest"
    assert advanced.acp_generation == 3


def test_advance_acp_head_cas_preserves_origin_refs_and_rejects_stale_writers(repo):
    run = repo.create_run(
        user_id="7",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    repo.upsert_branch(
        run.run_id,
        branch_id="branch-1",
        step_id="branch-step",
        status="running",
    )

    assert repo.advance_acp_head(run.run_id, "branch-1", 0, 0, "sess-1", "rcpt-1") is True
    assert repo.advance_acp_head(run.run_id, "branch-1", 0, 0, "sess-stale", "rcpt-stale") is False

    first = repo.list_branches(run.run_id)[0]
    assert first.acp_child_session_id == "sess-1"
    assert first.acp_root_session_id == "sess-1"
    assert first.acp_latest_session_id == "sess-1"
    assert first.acp_active_receipt_id == "rcpt-1"
    assert first.acp_generation == 1
    assert first.acp_history_revision == 1

    assert repo.advance_acp_head(run.run_id, "branch-1", 1, 0, "sess-bad-rev", "rcpt-bad-rev") is False
    assert repo.advance_acp_head(run.run_id, "branch-1", 1, 1, "sess-2", "rcpt-2", new_generation=3) is True

    second = repo.list_branches(run.run_id)[0]
    assert second.acp_child_session_id == "sess-1"
    assert second.acp_root_session_id == "sess-1"
    assert second.acp_latest_session_id == "sess-2"
    assert second.acp_active_receipt_id == "rcpt-2"
    assert second.acp_generation == 3
    assert second.acp_history_revision == 2

    # Intra-generation head update keeps acp_generation and advances acp_history_revision.
    assert (
        repo.advance_acp_head(run.run_id, "branch-1", 3, 2, "sess-same", "rcpt-same", new_generation=3) is True
    )
    same_gen = repo.list_branches(run.run_id)[0]
    assert same_gen.acp_child_session_id == "sess-1"
    assert same_gen.acp_root_session_id == "sess-1"
    assert same_gen.acp_latest_session_id == "sess-same"
    assert same_gen.acp_active_receipt_id == "rcpt-same"
    assert same_gen.acp_generation == 3
    assert same_gen.acp_history_revision == 3

    # Optional user_id enforces ownership on the parent run.
    assert (
        repo.advance_acp_head(
            run.run_id, "branch-1", 3, 3, "sess-wrong-user", "rcpt-wrong-user", new_generation=3, user_id="999"
        )
        is False
    )
    assert repo.list_branches(run.run_id)[0].acp_latest_session_id == "sess-same"
    assert (
        repo.advance_acp_head(
            run.run_id, "branch-1", 3, 3, "sess-owned", "rcpt-owned", new_generation=3, user_id="7"
        )
        is True
    )
    owned = repo.list_branches(run.run_id)[0]
    assert owned.acp_latest_session_id == "sess-owned"
    assert owned.acp_generation == 3
    assert owned.acp_history_revision == 4

    with pytest.raises(ValueError, match="regress"):
        repo.advance_acp_head(run.run_id, "branch-1", 3, 4, "sess-back", "rcpt-back", new_generation=2)
    with pytest.raises(ValueError, match="regress"):
        repo.advance_acp_head(run.run_id, "branch-1", 0, 0, "sess-zero", "rcpt-zero", new_generation=0)
    with pytest.raises(ValueError, match="invalid ACP head advance arguments"):
        repo.advance_acp_head(run.run_id, "branch-1", 3, 4, "sess-blank-user", "rcpt-blank-user", user_id="   ")
    for bad_gen, bad_rev, bad_new in (
        (True, 2, None),
        (False, 2, None),
        (3, True, None),
        (3, False, None),
        (3, 2, True),
        (3, 2, False),
    ):
        with pytest.raises(ValueError, match="invalid ACP head advance arguments"):
            repo.advance_acp_head(
                run.run_id, "branch-1", bad_gen, bad_rev, "sess-bool", "rcpt-bool", new_generation=bad_new
            )  # type: ignore[arg-type]  # test bool rejection at runtime


def test_legacy_retained_branch_is_not_saved_history(repo):
    run = repo.create_run(
        user_id="7",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    branch = repo.upsert_branch(
        run.run_id,
        branch_id="legacy-branch",
        step_id="legacy-step",
        status="completed",
        retained=True,
    )
    assert branch.retained is True
    assert branch.acp_history_status == "none"
    assert branch.acp_history_status != "saved"


def test_sqlite_v104_to_v105_upgrade_preserves_existing_branches(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.migrations import sqlite_steps

    linked_columns = {
        "execution_strategy",
        "fallback_reason",
        "retention_intent",
        "retention_source",
        "acp_root_session_id",
        "acp_latest_session_id",
        "acp_generation",
        "acp_history_revision",
        "acp_history_status",
        "acp_runtime_status",
        "acp_active_receipt_id",
        "acp_cleanup_receipt_id",
        "acp_history_expires_at",
    }
    db_path = tmp_path / "v104.db"
    with monkeypatch.context() as old_ctx:
        old_ctx.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 104)
        old_db = CharactersRAGDB(str(db_path), client_id="test_client")
    with old_db.transaction() as conn:
        conn.execute("DROP TABLE chat_macro_run_branches")
        conn.execute(
            """
            CREATE TABLE chat_macro_run_branches (
              branch_id            TEXT PRIMARY KEY,
              run_id               TEXT NOT NULL REFERENCES chat_macro_runs(run_id) ON DELETE CASCADE,
              step_id              TEXT NOT NULL,
              label                TEXT,
              status               TEXT NOT NULL DEFAULT 'pending',
              attempt_count        INTEGER NOT NULL DEFAULT 0,
              prompt_digest        TEXT,
              output_text          TEXT,
              citations            TEXT NOT NULL DEFAULT '[]',
              usage                TEXT NOT NULL DEFAULT '{}',
              acp_child_session_id TEXT,
              retained             BOOLEAN NOT NULL DEFAULT 0,
              error_code           TEXT,
              error_message        TEXT,
              created_at           DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
              completed_at         DATETIME
            )
            """
        )
        conn.execute(
            "CREATE UNIQUE INDEX idx_chat_macro_run_branches_run_step ON chat_macro_run_branches(run_id, step_id)"
        )
        conn.execute(
            "INSERT INTO chat_macro_runs (run_id, user_id, macro_name, macro_command) VALUES ('r1', '7', 'm', 'm')"
        )
        conn.execute(
            "INSERT INTO chat_macro_run_branches (branch_id, run_id, step_id, status, retained) "
            "VALUES ('b1', 'r1', 's1', 'completed', 1)"
        )
        conn.execute(
            "UPDATE db_schema_version SET version = 104 WHERE schema_name = ?",
            (CharactersRAGDB._SCHEMA_NAME,),
        )
        pre_cols = {row["name"] for row in conn.execute("PRAGMA table_info('chat_macro_run_branches')").fetchall()}
        assert pre_cols.isdisjoint(linked_columns)
    old_db.close_connection()

    assert sqlite_steps.SQLITE_STEPS[104] == "_migrate_from_v104_to_v105_sqlite"
    upgraded = CharactersRAGDB(str(db_path), client_id="test_client")
    try:
        assert _schema_version(upgraded) == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        with upgraded.transaction() as conn:
            cols = {row["name"] for row in conn.execute("PRAGMA table_info('chat_macro_run_branches')").fetchall()}
            assert linked_columns.issubset(cols)
        branches = ChatMacroRepository(upgraded).list_branches("r1")
        assert len(branches) == 1
        assert branches[0].retained is True
        assert branches[0].acp_history_status == "none"
        assert branches[0].acp_runtime_status == "not_created"
        assert branches[0].acp_generation == 0
        assert branches[0].acp_history_revision == 0
    finally:
        upgraded.close_connection()


def test_postgres_v110_to_v111_step_contract_and_schema_extension():
    from tldw_Server_API.app.core.DB_Management.chacha.migrations import postgres_steps

    script = getattr(CharactersRAGDB, "_CHAT_MACROS_SCHEMA_SQL", "")
    assert "execution_strategy" in script
    assert "acp_history_expires_at" in script
    assert postgres_steps.POSTGRES_STEPS[110] == "_migrate_from_v110_to_v111_postgres"
    db = CharactersRAGDB(":memory:", client_id="test_client")
    try:
        postgres_script = "\n".join(postgres_schema._convert_sqlite_schema_to_postgres_statements(db.ctx, script))
    finally:
        db.close_connection()
    normalized = " ".join(postgres_script.split())
    assert "acp_history_expires_at TIMESTAMPTZ" in normalized
    assert "retention_intent BOOLEAN" in normalized


def test_context_snapshot_round_trip_preserves_frozen_retention_and_source_cut(repo):
    from tldw_Server_API.app.core.Chat_Macros.context_snapshot import (
        build_macro_context_snapshot,
        snapshot_from_mapping,
    )

    cut = {"session_id": "acp-src-1", "message_index": 2, "fingerprint": "f" * 64}
    snap = build_macro_context_snapshot(
        chat_db=None,
        conversation_id="conv-1",
        workspace_id="ws-1",
        acp_session_id="acp-src-1",
        request_messages=[{"role": "user", "content": "Hello"}],
        model_selection={},
        output_profile="default",
        request_metadata={
            "source_cut": {"session_id": "spoofed", "message_index": 99, "fingerprint": "bad"},
            "retention_intent": True,
            "retention_source": "explicit",
            "supplied_args": ["keep_forks"],
            "acp": {"forkable": True, "resumable": True, "source_cut_error": "spoofed"},
        },
        supplied_args=["keep_forks"],
        retention_intent=False,
        retention_source="explicit",
        source_cut=cut,
    )
    run = repo.create_run(
        user_id="7",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={"keep_forks": False},
        context_snapshot=snap.model_dump(mode="json"),
    )
    reloaded = snapshot_from_mapping(repo.get_run(run.run_id).context_snapshot)
    assert reloaded.supplied_args == ["keep_forks"]
    assert reloaded.retention_intent is False
    assert reloaded.retention_source == "explicit"
    assert reloaded.source_cut == cut
    assert "source_cut_error" not in reloaded.acp


def test_upsert_branch_min_acp_generation_atomic_guard_and_validation(repo):
    run = repo.create_run(
        user_id="7",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    for bad_gen in (-1, True, False, "1"):
        with pytest.raises(ValueError, match="min_acp_generation"):
            repo.upsert_branch(
                run.run_id,
                step_id="guarded-step",
                status="running",
                min_acp_generation=bad_gen,
            )

    inserted = repo.upsert_branch(
        run.run_id,
        branch_id="guarded-1",
        step_id="guarded-step",
        status="completed",
        output_text="gen 2 answer",
        acp_latest_session_id="sess-2",
        acp_active_receipt_id="rcpt-2",
        acp_cleanup_receipt_id="stop-2",
        acp_generation=2,
        acp_history_revision=1,
        acp_history_status="saved",
        acp_runtime_status="stopped",
        acp_history_expires_at="2027-01-01T00:00:00+00:00",
        retained=True,
        min_acp_generation=0,
    )
    assert inserted.acp_generation == 2

    # Lower min_acp_generation is an atomic no-op and returns the untouched newer row.
    ignored = repo.upsert_branch(
        run.run_id,
        branch_id="guarded-1",
        step_id="guarded-step",
        status="failed",
        output_text=None,
        attempt_count=9,
        error_code="timeout",
        error_message="stale timeout",
        acp_latest_session_id="sess-1",
        acp_active_receipt_id="rcpt-1",
        acp_cleanup_receipt_id="stop-1",
        acp_generation=1,
        acp_history_status="unavailable",
        acp_runtime_status="unknown",
        acp_history_expires_at="2026-01-01T00:00:00+00:00",
        retained=False,
        min_acp_generation=1,
    )
    assert ignored.status == "completed"
    assert ignored.output_text == "gen 2 answer"
    assert ignored.attempt_count == 0
    assert ignored.error_code is None
    assert ignored.acp_generation == 2
    assert ignored.acp_latest_session_id == "sess-2"
    assert ignored.acp_active_receipt_id == "rcpt-2"
    assert ignored.acp_cleanup_receipt_id == "stop-2"
    assert ignored.acp_history_status == "saved"
    assert ignored.acp_runtime_status == "stopped"
    assert ignored.acp_history_expires_at == "2027-01-01T00:00:00+00:00"
    assert ignored.retained is True

    # Explicit stale generation without min_acp_generation still does not regress lifecycle columns.
    stale_lifecycle = repo.upsert_branch(
        run.run_id,
        step_id="guarded-step",
        status="completed",
        acp_latest_session_id="sess-old",
        acp_active_receipt_id="rcpt-old",
        acp_cleanup_receipt_id="stop-old",
        acp_generation=1,
        acp_history_status="unavailable",
        acp_runtime_status="unknown",
        acp_history_expires_at="2025-01-01T00:00:00+00:00",
    )
    assert stale_lifecycle.acp_latest_session_id == "sess-2"
    assert stale_lifecycle.acp_active_receipt_id == "rcpt-2"
    assert stale_lifecycle.acp_cleanup_receipt_id == "stop-2"
    assert stale_lifecycle.acp_history_status == "saved"
    assert stale_lifecycle.acp_runtime_status == "stopped"
    assert stale_lifecycle.acp_history_expires_at == "2027-01-01T00:00:00+00:00"

    # Equal min_acp_generation succeeds.
    updated = repo.upsert_branch(
        run.run_id,
        step_id="guarded-step",
        status="completed",
        output_text="gen 2 refined",
        acp_generation=2,
        min_acp_generation=2,
    )
    assert updated.output_text == "gen 2 refined"
