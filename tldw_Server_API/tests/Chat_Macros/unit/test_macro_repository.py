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
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    second = repo.create_run(
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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


@pytest.mark.parametrize("lost", ["chat_macro_runs", "chat_macro_run_branches"])
def test_current_schema_refuses_missing_chat_macro_authority(tmp_path, lost):
    db_path = tmp_path / "drifted.db"
    db = CharactersRAGDB(str(db_path), client_id="test_client")
    db.close_connection()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(f"DROP TABLE {lost}")
    with pytest.raises(Exception, match="native_owner_macro_catalog_invalid"):
        CharactersRAGDB(str(db_path), client_id="test_client")


def test_current_schema_still_repairs_authored_macro_tables(tmp_path):
    db_path = tmp_path / "authored.db"
    db = CharactersRAGDB(str(db_path), client_id="test_client")
    db.close_connection()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DROP TABLE chat_macro_settings")
        conn.execute("DROP TABLE chat_macro_registry")
    reopened = CharactersRAGDB(str(db_path), client_id="test_client")
    try:
        assert {"chat_macro_settings", "chat_macro_registry"}.issubset(_table_names(reopened))
    finally:
        reopened.close_connection()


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
        admission=repo.db.capture_chat_write_admission(),
        user_id=repo.db.client_id,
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


def test_legacy_macro_detail_does_not_provision_owner_lifecycle(raw_db, repo, monkeypatch):
    monkeypatch.delenv("CHAT_ERASURE_ENABLED", raising=False)
    with raw_db.transaction() as conn:
        conn.execute(
            "INSERT INTO chat_macro_runs(run_id,user_id,macro_name,macro_command) VALUES ('legacy',?,'saved','saved')",
            (raw_db.client_id,),
        )

    run, branches = repo.get_pre_cutover_detail("legacy")
    assert (run.run_id, branches) == ("legacy", [])
    with raw_db.transaction() as conn:
        assert conn.execute(
            "SELECT 1 FROM native_chat_owner_lifecycle WHERE client_id=?", (raw_db.client_id,),
        ).fetchone() is None


def test_macro_catalog_refuses_case_insensitive_temp_shadow(raw_db, repo):
    with raw_db.transaction() as conn:
        conn.execute("CREATE TEMP TABLE CHAT_MACRO_RUNS (run_id TEXT)")
    try:
        with pytest.raises(ConflictError, match="native_owner_macro_catalog_invalid"):
            repo.ensure_ready()
    finally:
        with raw_db.transaction() as conn:
            conn.execute("DROP TABLE temp.CHAT_MACRO_RUNS")
