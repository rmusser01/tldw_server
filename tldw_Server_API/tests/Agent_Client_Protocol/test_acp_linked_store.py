"""Tests for Task 3 linked ACP contracts, fenced claims, and receipt persistence."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    OperationReceipt,
    SourceCut,
    StopEvidence,
)
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB

pytestmark = pytest.mark.unit


def _create_v20_acp_db(path: Path) -> None:
    """Create a minimal pre-v21 ACP SQLite database preserving existing rows."""
    with closing(sqlite3.connect(str(path))) as conn:
        conn.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                agent_type TEXT NOT NULL DEFAULT 'custom',
                name TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                cwd TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_activity_at TEXT,
                message_count INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                bootstrap_ready INTEGER NOT NULL DEFAULT 1,
                needs_bootstrap INTEGER NOT NULL DEFAULT 0,
                forked_from TEXT,
                tags TEXT NOT NULL DEFAULT '[]',
                mcp_servers TEXT NOT NULL DEFAULT '[]',
                persona_id TEXT,
                workspace_id TEXT,
                workspace_group_id TEXT,
                scope_snapshot_id TEXT,
                sandbox_session_id TEXT,
                sandbox_run_id TEXT,
                policy_snapshot_version TEXT,
                policy_snapshot_fingerprint TEXT,
                policy_snapshot_refreshed_at TEXT,
                policy_summary TEXT,
                policy_provenance_summary TEXT,
                policy_refresh_error TEXT,
                model TEXT,
                token_budget INTEGER DEFAULT NULL,
                auto_terminate_at_budget INTEGER NOT NULL DEFAULT 0,
                budget_exhausted INTEGER NOT NULL DEFAULT 0,
                ancestry_chain_json TEXT
            );
            CREATE TABLE session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                message_index INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                raw_data TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );
            CREATE TABLE agent_registry (
                agent_type TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                command TEXT NOT NULL DEFAULT '',
                args TEXT NOT NULL DEFAULT '[]',
                env TEXT NOT NULL DEFAULT '{}',
                requires_api_key TEXT,
                is_default INTEGER NOT NULL DEFAULT 0,
                install_instructions TEXT NOT NULL DEFAULT '[]',
                docs_url TEXT,
                mcp_orchestration TEXT NOT NULL DEFAULT 'agent_driven',
                mcp_entry_tool TEXT NOT NULL DEFAULT 'execute',
                mcp_structured_response INTEGER NOT NULL DEFAULT 0,
                mcp_llm_provider TEXT,
                mcp_llm_model TEXT,
                mcp_max_iterations INTEGER NOT NULL DEFAULT 20,
                mcp_refresh_tools INTEGER NOT NULL DEFAULT 0,
                entrypoint_strategy TEXT NOT NULL DEFAULT 'documented_candidate',
                acp_command TEXT NOT NULL DEFAULT '',
                acp_args TEXT NOT NULL DEFAULT '[]',
                adapter_source TEXT,
                adapter_package TEXT,
                adapter_version TEXT,
                adapter_version_policy TEXT NOT NULL DEFAULT 'unknown',
                adapter_install_source TEXT NOT NULL DEFAULT 'unknown',
                adapter_docs_url TEXT,
                certification_blocker TEXT,
                credential_policy TEXT NOT NULL DEFAULT 'unknown',
                runtime_backend TEXT NOT NULL DEFAULT 'acp_downstream',
                source TEXT NOT NULL DEFAULT 'api',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            INSERT INTO sessions (session_id, user_id, name, created_at)
            VALUES ('legacy-session-1', 7, 'Existing Session', '2026-09-01T00:00:00+00:00');
            INSERT INTO session_messages (session_id, message_index, role, content, timestamp)
            VALUES ('legacy-session-1', 0, 'user', 'hello', '2026-09-01T00:00:01+00:00');
            INSERT INTO agent_registry (agent_type, name, created_at, updated_at)
            VALUES ('legacy-agent', 'Legacy Agent', '2026-09-01T00:00:00+00:00', '2026-09-01T00:00:00+00:00');
            PRAGMA user_version = 20;
            """
        )
        conn.commit()


def test_linked_models_enforce_strict_validation() -> None:
    branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
    cut = SourceCut(session_id="sess-1", message_index=0, fingerprint="fp-1")
    receipt = OperationReceipt(
        receipt_id="rcpt-1",
        branch=branch,
        generation=1,
        kind="create",
        state="pending",
        input_fingerprint="input-v1",
    )
    evidence = StopEvidence(
        operation_id="rcpt-1",
        runtime_stopped=True,
        resources_destroyed=True,
        not_created=False,
    )
    assert receipt.session_id is None
    assert receipt.turn_id is None
    assert receipt.job_key is None
    assert receipt.runtime_state == "not_created"
    assert cut.message_index == 0
    assert evidence.operation_id == "rcpt-1"

    with pytest.raises(ValidationError):
        BranchRef(user_id=7, run_id="   ", branch_id="branch-1")
    with pytest.raises(ValidationError):
        BranchRef(user_id=True, run_id="run-1", branch_id="branch-1")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SourceCut(session_id="sess-1", message_index=-1, fingerprint="fp-1")
    with pytest.raises(ValidationError):
        OperationReceipt(
            receipt_id="rcpt-1",
            branch=branch,
            generation=1,
            kind="invalid",  # type: ignore[arg-type]
            state="pending",
            input_fingerprint="input-v1",
        )


def test_reopen_claim_replays_after_connection_restart(tmp_path: Path) -> None:
    filename = str(tmp_path / "acp.db")
    branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
    db = ACPSessionsDB(db_path=filename)
    first = ACPLinkedStore(db).claim_operation(branch, 0, 0, "open-1", "reopen", "input-v1")
    db.close()

    restored = ACPSessionsDB(db_path=filename)
    try:
        store = ACPLinkedStore(restored)
        replay = store.claim_operation(branch, 0, 0, "open-1", "reopen", "input-v1")
        assert replay.receipt_id == first.receipt_id
        assert replay.generation == 1
        assert store.get_operation(branch, "open-1", "reopen") == first
        assert store.get_operation_by_id(first.receipt_id) == first
    finally:
        restored.close()


def test_claim_conflict_on_same_key_with_mismatched_input_or_fence(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        store.claim_operation(branch, 0, 0, "open-1", "reopen", "input-v1")

        for args in (
            (0, 0, "open-1", "reopen", "input-v2"),
            (1, 0, "open-1", "reopen", "input-v1"),
            (0, 1, "open-1", "reopen", "input-v1"),
        ):
            with pytest.raises(LinkedACPError) as exc_info:
                store.claim_operation(branch, *args)
            assert exc_info.value.code == "idempotency_input_conflict"
    finally:
        db.close()


def test_independent_connections_compete_cleanly_on_same_branch(tmp_path: Path) -> None:
    filename = str(tmp_path / "acp.db")
    branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
    with closing(ACPSessionsDB(db_path=filename)) as db_a, closing(ACPSessionsDB(db_path=filename)) as db_b:
        store_a = ACPLinkedStore(db_a)
        store_b = ACPLinkedStore(db_b)
        first = store_a.claim_operation(branch, 0, 0, "create-a", "create", "fp-a")
        with pytest.raises(LinkedACPError) as exc_info:
            store_b.claim_operation(branch, 0, 0, "create-b", "create", "fp-b")
        assert exc_info.value.code == "stale_branch_generation"
        replay = store_b.claim_operation(branch, 0, 0, "create-a", "create", "fp-a")
        assert replay.receipt_id == first.receipt_id
        assert store_b.get_branch_fence(branch)["current_generation"] == 1


def test_stale_generation_and_history_revision_are_rejected(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        assert created.generation == 1

        with pytest.raises(LinkedACPError) as exc_gen:
            store.claim_operation(branch, 0, 0, "c2", "create", "fp-2")
        assert exc_gen.value.code == "stale_branch_generation"

        with pytest.raises(LinkedACPError) as exc_rev:
            store.claim_operation(branch, 1, 9, "p1", "prompt", "fp-p")
        assert exc_rev.value.code == "stale_branch_generation"
    finally:
        db.close()


def test_failed_create_consumes_generation_and_allows_next_generation(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        first = store.claim_operation(branch, 0, 0, "create-1", "create", "fp-1")
        assert first.generation == 1
        assert (
            store.mark_stop(
                first.receipt_id,
                StopEvidence(
                    operation_id=first.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
            is True
        )

        with pytest.raises(LinkedACPError) as exc_info:
            store.claim_operation(branch, 0, 0, "create-2", "create", "fp-2")
        assert exc_info.value.code == "stale_branch_generation"

        second = store.claim_operation(branch, 1, 0, "create-2", "create", "fp-2")
        assert second.generation == 2
        assert second.receipt_id != first.receipt_id
    finally:
        db.close()


def test_pending_and_active_create_block_overlapping_create_or_reopen(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")

        with pytest.raises(LinkedACPError) as exc_pending:
            store.claim_operation(branch, 1, 0, "c2", "reopen", "fp-2")
        assert exc_pending.value.code == "operation_in_progress"

        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 1)
        with pytest.raises(LinkedACPError) as exc_active:
            store.claim_operation(branch, 1, 0, "c2", "reopen", "fp-2")
        assert exc_active.value.code == "cleanup_pending"

        stop = store.claim_operation(branch, 1, 0, "s1", "stop", "fp-stop")
        with pytest.raises(LinkedACPError) as exc_prompt_blocked:
            store.claim_operation(branch, 1, 0, "p1", "prompt", "fp-p1")
        assert exc_prompt_blocked.value.code == "cleanup_pending"

        assert (
            store.mark_stop(
                stop.receipt_id,
                StopEvidence(
                    operation_id=stop.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        reopened = store.claim_operation(branch, 1, 0, "c2", "reopen", "fp-2")
        assert reopened.generation == 2
    finally:
        db.close()


def test_prompt_in_progress_blocks_second_prompt(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 1)

        prompt = store.claim_operation(branch, 1, 0, "p1", "prompt", "fp-p1")
        assert prompt.turn_id is not None
        assert prompt.session_id == "sess-1"

        with pytest.raises(LinkedACPError) as exc_info:
            store.claim_operation(branch, 1, 0, "p2", "prompt", "fp-p2")
        assert exc_info.value.code == "prompt_in_progress"
    finally:
        db.close()


def test_record_runtime_rejects_stale_epoch_and_stopped_or_mismatched_receipt(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 3)

        with pytest.raises(LinkedACPError) as exc_stale:
            store.record_runtime(created.receipt_id, "sess-1", "owner-1", 2)
        assert exc_stale.value.code == "stale_owner_epoch"

        with pytest.raises(LinkedACPError) as exc_mismatch:
            store.record_runtime(created.receipt_id, "sess-other", "owner-1", 4)
        assert exc_mismatch.value.code == "invalid_operation_claim"

        assert (
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id=created.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        with pytest.raises(LinkedACPError) as exc_stopped:
            store.record_runtime(created.receipt_id, "sess-1", "owner-1", 5)
        assert exc_stopped.value.code == "invalid_operation_claim"
    finally:
        db.close()


def test_mark_stop_requires_matching_complete_evidence(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 1)

        with pytest.raises(LinkedACPError) as exc_mismatch:
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id="other-id",
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
        assert exc_mismatch.value.code == "stop_evidence_mismatch"

        with pytest.raises(LinkedACPError) as exc_contradict:
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id=created.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
        assert exc_contradict.value.code == "stop_evidence_mismatch"

        partial = store.mark_stop(
            created.receipt_id,
            StopEvidence(
                operation_id=created.receipt_id,
                runtime_stopped=True,
                resources_destroyed=False,
                not_created=False,
            ),
        )
        assert partial is False
        saved_partial = store.get_operation_by_id(created.receipt_id)
        assert saved_partial is not None
        assert saved_partial.state == "recovery_required"
        assert saved_partial.runtime_state == "unknown"

        with pytest.raises(LinkedACPError) as exc_blocked:
            store.claim_operation(branch, 1, 0, "c2", "reopen", "fp-2")
        assert exc_blocked.value.code == "recovery_required"

        done = store.mark_stop(
            created.receipt_id,
            StopEvidence(
                operation_id=created.receipt_id,
                runtime_stopped=True,
                resources_destroyed=True,
                not_created=False,
            ),
        )
        assert done is True
        saved_done = store.get_operation_by_id(created.receipt_id)
        assert saved_done is not None
        assert saved_done.state == "completed"
        assert saved_done.runtime_state == "stopped"
    finally:
        db.close()


def test_receipts_and_cleanup_handles_survive_session_deletion(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 1)
        store.set_cleanup_handle(created.receipt_id, "cleanup-handle-42")
        store.seed_linked_session(
            session_id="sess-1",
            user_id=7,
            run_id="run-1",
            branch_id="branch-1",
            generation=1,
            root_session_id="sess-1",
        )

        assert db.delete_session("sess-1") is True
        retained = store.get_operation_by_id(created.receipt_id)
        assert retained is not None
        assert retained.cleanup_handle == "cleanup-handle-42"
        assert retained.session_id == "sess-1"
    finally:
        db.close()


def test_acp_v20_to_v21_upgrade_preserves_existing_rows_and_installs_linked_schema(tmp_path: Path) -> None:
    path = tmp_path / "legacy_acp.db"
    _create_v20_acp_db(path)

    with closing(ACPSessionsDB(db_path=str(path))) as db:
        session = db.get_session("legacy-session-1")
        assert session is not None
        assert session["name"] == "Existing Session"
        assert session["linked_run_id"] is None
        assert session["linked_branch_id"] is None
        assert session["linked_generation"] is None
        assert session["linked_root_session_id"] is None
        assert session["linked_conversation_activity_at"] is None
        assert session["linked_history_status"] is None
        assert session["linked_history_bytes"] == 0
        assert session["linked_stop_intent_at"] is None
        assert session["linked_stop_reason"] is None
        assert [m["content"] for m in db.get_messages("legacy-session-1")] == ["hello"]
        assert db.get_agent_entry("legacy-agent") is not None

        conn = db._get_conn()
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 21
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {
            "acp_linked_branch_fences",
            "acp_linked_operation_receipts",
            "acp_linked_capacity_reservations",
        }.issubset(tables)

        # Ensure metadata/budget/status/close updates leave linked_conversation_activity_at untouched.
        store = ACPLinkedStore(db)
        anchor = "2026-09-27T10:00:00+00:00"
        store.seed_linked_session(
            session_id="linked-1",
            user_id=7,
            run_id="run-1",
            branch_id="branch-1",
            generation=1,
            root_session_id="linked-1",
            conversation_activity_at=anchor,
        )
        db.update_policy_snapshot_state(
            "linked-1",
            policy_snapshot_version="v1",
            policy_snapshot_fingerprint="fp",
            policy_snapshot_refreshed_at=None,
            policy_summary=None,
            policy_provenance_summary=None,
            policy_refresh_error=None,
        )
        db.update_session_budget("linked-1", 1000, False)
        db.update_activity("linked-1")
        db.close_session("linked-1")
        updated = db.get_session("linked-1")
        assert updated is not None
        assert updated["linked_conversation_activity_at"] == anchor
