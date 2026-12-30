"""Tests for Task 3 linked ACP contracts, fenced claims, and receipt persistence."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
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
        BranchRef(user_id=True, run_id="run-1", branch_id="branch-1")  # type: ignore[arg-type]  # test bool rejection
    with pytest.raises(ValidationError):
        SourceCut(session_id="sess-1", message_index=-1, fingerprint="fp-1")
    with pytest.raises(ValidationError):
        OperationReceipt(
            receipt_id="rcpt-1",
            branch=branch,
            generation=1,
            kind="invalid",  # type: ignore[arg-type]  # test invalid literal rejection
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
    branch_distinct = BranchRef(user_id=7, run_id="run-distinct", branch_id="branch-1")
    branch_same = BranchRef(user_id=7, run_id="run-same", branch_id="branch-1")
    # Ensure schema is initialized before concurrent writers race on the file.
    with closing(ACPSessionsDB(db_path=filename)) as bootstrap:
        bootstrap._get_conn()

    def race_claim(branch: BranchRef, key: str, fp: str, barrier: Barrier) -> tuple[str, OperationReceipt | str]:
        with closing(ACPSessionsDB(db_path=filename)) as db:
            store = ACPLinkedStore(db)
            barrier.wait(timeout=10)
            try:
                return ("ok", store.claim_operation(branch, 0, 0, key, "create", fp))
            except LinkedACPError as exc:
                return ("err", exc.code)

    distinct_barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        distinct_results = list(
            pool.map(
                lambda args: race_claim(branch_distinct, args[0], args[1], distinct_barrier),
                [("create-a", "fp-a"), ("create-b", "fp-b")],
            )
        )
    ok_results = [value for kind, value in distinct_results if kind == "ok"]
    err_results = [value for kind, value in distinct_results if kind == "err"]
    assert len(ok_results) == 1
    assert isinstance(ok_results[0], OperationReceipt)
    assert ok_results[0].generation == 1
    assert err_results == ["stale_branch_generation"]

    same_barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        same_results = list(
            pool.map(
                lambda _: race_claim(branch_same, "create-same", "fp-same", same_barrier),
                range(2),
            )
        )
    assert [kind for kind, _ in same_results] == ["ok", "ok"]
    first_same, second_same = same_results[0][1], same_results[1][1]
    assert isinstance(first_same, OperationReceipt) and isinstance(second_same, OperationReceipt)
    assert first_same.receipt_id == second_same.receipt_id
    assert first_same.generation == second_same.generation == 1

    with closing(ACPSessionsDB(db_path=filename)) as check_db:
        store = ACPLinkedStore(check_db)
        assert store.get_branch_fence(branch_distinct)["current_generation"] == 1
        assert store.get_branch_fence(branch_same)["current_generation"] == 1
        conn = check_db._get_conn()
        distinct_count = conn.execute(
            "SELECT COUNT(*) FROM acp_linked_operation_receipts WHERE run_id = ?",
            (branch_distinct.run_id,),
        ).fetchone()[0]
        same_count = conn.execute(
            "SELECT COUNT(*) FROM acp_linked_operation_receipts WHERE run_id = ?",
            (branch_same.run_id,),
        ).fetchone()[0]
        assert distinct_count == 1
        assert same_count == 1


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


def test_prompt_claim_rejects_creating_unknown_recovery_and_stopping_generations(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-prompt-gates", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")

        # Still creating (no active session_id yet).
        with pytest.raises(LinkedACPError) as exc_creating:
            store.claim_operation(branch, 1, 0, "p-creating", "prompt", "fp-p")
        assert exc_creating.value.code == "operation_in_progress"

        # Partial stop leaves recovery_required / unknown.
        assert (
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id=created.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=False,
                    not_created=False,
                ),
            )
            is False
        )
        with pytest.raises(LinkedACPError) as exc_recovery:
            store.claim_operation(branch, 1, 0, "p-recovery", "prompt", "fp-p")
        assert exc_recovery.value.code == "recovery_required"

        # Fresh branch where create is active, then stop receipt exists (stopping).
        branch_stop = BranchRef(user_id=7, run_id="run-prompt-stopping", branch_id="branch-1")
        c2 = store.claim_operation(branch_stop, 0, 0, "c2", "create", "fp-2")
        store.record_runtime(c2.receipt_id, "sess-2", "owner-1", 1)
        store.claim_operation(branch_stop, 1, 0, "s2", "stop", "fp-s")
        with pytest.raises(LinkedACPError) as exc_stopping:
            store.claim_operation(branch_stop, 1, 0, "p-stopping", "prompt", "fp-p")
        assert exc_stopping.value.code == "cleanup_pending"
    finally:
        db.close()


def test_mark_stop_rejects_contradictory_partial_and_prompt_receipts(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-stop-strict", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 1)
        prompt = store.claim_operation(branch, 1, 0, "p1", "prompt", "fp-p")

        # Prompt receipts cannot be passed to mark_stop.
        with pytest.raises(LinkedACPError) as exc_prompt:
            store.mark_stop(
                prompt.receipt_id,
                StopEvidence(
                    operation_id=prompt.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
        assert exc_prompt.value.code == "invalid_operation_claim"

        # Record partial stop (runtime_stopped=True, resources_destroyed=False).
        assert (
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id=created.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=False,
                    not_created=False,
                ),
            )
            is False
        )
        # Contradictory partial evidence must reject instead of merging to (1,1) while unknown.
        with pytest.raises(LinkedACPError) as exc_contradict_partial:
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id=created.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
        assert exc_contradict_partial.value.code == "stop_evidence_mismatch"

        # Even without a session_id, not_created=True conflicts with runtime_stopped=1.
        branch_no_sess = BranchRef(user_id=7, run_id="run-stop-nosess", branch_id="branch-1")
        c_ns = store.claim_operation(branch_no_sess, 0, 0, "c-ns", "create", "fp-ns")
        assert (
            store.mark_stop(
                c_ns.receipt_id,
                StopEvidence(
                    operation_id=c_ns.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=False,
                    not_created=False,
                ),
            )
            is False
        )
        with pytest.raises(LinkedACPError) as exc_not_created:
            store.mark_stop(
                c_ns.receipt_id,
                StopEvidence(
                    operation_id=c_ns.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
        assert exc_not_created.value.code == "stop_evidence_mismatch"

        # Cascading stop with not_created=True must reject if create already has session_id.
        stop = store.claim_operation(branch, 1, 0, "s1", "stop", "fp-s")
        with pytest.raises(LinkedACPError) as exc_cascade:
            store.mark_stop(
                stop.receipt_id,
                StopEvidence(
                    operation_id=stop.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
        assert exc_cascade.value.code == "stop_evidence_mismatch"

        # Completing create while a stop receipt is pending completes the pending stop receipt too.
        branch_pend = BranchRef(user_id=7, run_id="run-stop-pending", branch_id="branch-1")
        c_p = store.claim_operation(branch_pend, 0, 0, "c-p", "create", "fp-cp")
        store.record_runtime(c_p.receipt_id, "sess-cp", "owner-1", 1)
        s_p = store.claim_operation(branch_pend, 1, 0, "s-p", "stop", "fp-sp")
        assert (
            store.mark_stop(
                c_p.receipt_id,
                StopEvidence(
                    operation_id=c_p.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        saved_stop = store.get_operation_by_id(s_p.receipt_id)
        assert saved_stop is not None
        assert saved_stop.state == "completed"
        assert saved_stop.runtime_state == "stopped"
        reopened = store.claim_operation(branch_pend, 1, 0, "r-p", "reopen", "fp-rp")
        assert reopened.generation == 2
    finally:
        db.close()


def test_record_runtime_prevents_resurrection_cross_owner_epoch_and_wrong_session(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-resurrect", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 2)
        prompt = store.claim_operation(branch, 1, 0, "p1", "prompt", "fp-p")

        # Another owner cannot share max_epoch on another receipt in the same generation.
        with pytest.raises(LinkedACPError) as exc_cross_owner:
            store.record_runtime(prompt.receipt_id, "sess-1", "owner-2", 2)
        assert exc_cross_owner.value.code == "stale_owner_epoch"

        # Stop receipt with session_id=None cannot bind to an unrelated session_id.
        branch_unbound_stop = BranchRef(user_id=7, run_id="run-stop-unbound", branch_id="branch-1")
        store.claim_operation(branch_unbound_stop, 0, 0, "c-u", "create", "fp-cu")
        s_u = store.claim_operation(branch_unbound_stop, 1, 0, "s-u", "stop", "fp-su")
        assert s_u.session_id is None
        with pytest.raises(LinkedACPError) as exc_orphan_sess:
            store.record_runtime(s_u.receipt_id, "sess-orphan", "owner-1", 1)
        assert exc_orphan_sess.value.code == "invalid_operation_claim"

        # Bound create->stop rejects wrong session on stop and re-binding create after stop.
        branch_stop = BranchRef(user_id=7, run_id="run-stop-sess", branch_id="branch-1")
        c_s = store.claim_operation(branch_stop, 0, 0, "c-s", "create", "fp-cs")
        store.record_runtime(c_s.receipt_id, "sess-real", "owner-1", 1)
        s_s = store.claim_operation(branch_stop, 1, 0, "s-s", "stop", "fp-ss")
        with pytest.raises(LinkedACPError) as exc_wrong_sess:
            store.record_runtime(s_s.receipt_id, "sess-wrong", "owner-1", 2)
        assert exc_wrong_sess.value.code == "invalid_operation_claim"
        # Create receipt cannot be re-bound once a stop receipt exists on the generation.
        with pytest.raises(LinkedACPError) as exc_after_stop:
            store.record_runtime(c_s.receipt_id, "sess-real", "owner-1", 3)
        assert exc_after_stop.value.code == "cleanup_pending"
        # Stop receipt itself can record the stopping owner/epoch when session matches.
        store.record_runtime(s_s.receipt_id, "sess-real", "owner-1", 2)

        # Partial stop (recovery_required/unknown) cannot be resurrected by record_runtime.
        assert (
            store.mark_stop(
                created.receipt_id,
                StopEvidence(
                    operation_id=created.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=False,
                    not_created=False,
                ),
            )
            is False
        )
        with pytest.raises(LinkedACPError) as exc_resurrect:
            store.record_runtime(created.receipt_id, "sess-1", "owner-1", 5)
        assert exc_resurrect.value.code == "invalid_operation_claim"
    finally:
        db.close()


def test_mark_completed_and_mark_recovery_required_enforce_state_guards(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-guards", branch_id="branch-1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")
        store.record_runtime(created.receipt_id, "sess-1", "owner-1", 1)
        stop = store.claim_operation(branch, 1, 0, "s1", "stop", "fp-s")

        # Cannot mark a stop receipt completed without verified stop evidence.
        with pytest.raises(LinkedACPError) as exc_complete_stop:
            store.mark_completed(stop.receipt_id)
        assert exc_complete_stop.value.code == "stop_evidence_mismatch"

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
        # Cannot regress a verified-stopped receipt back to recovery_required.
        with pytest.raises(LinkedACPError) as exc_regress_stop:
            store.mark_recovery_required(stop.receipt_id)
        assert exc_regress_stop.value.code == "invalid_operation_claim"
        with pytest.raises(LinkedACPError) as exc_regress_create:
            store.mark_recovery_required(created.receipt_id)
        assert exc_regress_create.value.code == "invalid_operation_claim"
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
        fence_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info('acp_linked_branch_fences')").fetchall()
        }
        assert {"stopped_generation", "stopped_not_created", "stopped_replay_window_seconds"}.issubset(fence_cols)
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_sessions_linked_branch" in indexes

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


def _make_limits(**overrides: object) -> LinkedCapacityLimits:
    defaults: dict[str, object] = {
        "owner_history_bytes": 4096,
        "global_history_bytes": 8192,
        "owner_copies": 4,
        "global_copies": 8,
        "owner_receipts": 16,
        "global_receipts": 32,
        "owner_runtime_slots": 4,
        "global_runtime_slots": 8,
        "receipt_replay_seconds": 60,
    }
    defaults.update(overrides)
    return LinkedCapacityLimits(**defaults)  # type: ignore[arg-type]  # helper overrides are valid ints


def test_fresh_schema_installs_stopped_generation_and_linked_branch_index(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "fresh_acp.db"))
    try:
        conn = db._get_conn()
        fence_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info('acp_linked_branch_fences')").fetchall()
        }
        assert {"stopped_generation", "stopped_not_created", "stopped_replay_window_seconds"}.issubset(fence_cols)
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_sessions_linked_branch" in indexes
    finally:
        db.close()


def test_reopen_after_reclaim_completed_receipts_and_prompt_reports_cleanup_pending(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "reopen_after_gc.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _make_limits()
        branch = BranchRef(user_id=7, run_id="run-gc-reopen", branch_id="b1")
        c1 = store.claim_operation(branch, 0, 0, "c1", "create", "fp-c1")
        store.reserve_capacity(c1.receipt_id, 512, 1, 1, 1, limits)
        store.record_runtime(c1.receipt_id, "sess-1", "owner-1", 1)
        store.seed_linked_session(
            session_id="sess-1",
            user_id=7,
            run_id=branch.run_id,
            branch_id=branch.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=512,
        )
        assert (
            store.mark_stop(
                c1.receipt_id,
                StopEvidence(
                    operation_id=c1.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        store.mark_refs_reconciled(c1.receipt_id)
        assert store.reclaim_completed_receipts(datetime.now(timezone.utc) + timedelta(days=2)) == 1
        assert store.get_operation_by_id(c1.receipt_id) is None

        fence = store.get_branch_fence(branch)
        assert fence is not None
        assert fence["current_generation"] == 1
        assert fence["stopped_generation"] == 1

        # Prompting a reclaimed stopped generation reports cleanup_pending, not operation_in_progress.
        with pytest.raises(LinkedACPError) as exc_prompt:
            store.claim_operation(branch, 1, 0, "p1", "prompt", "fp-p1")
        assert exc_prompt.value.code == "cleanup_pending"

        # Reopen succeeds once stopped_generation >= current_gen and no live session/reservation remains.
        reopened = store.claim_operation(branch, 1, 0, "r2", "reopen", "fp-r2")
        assert reopened.generation == 2

        # Negative guard 1: stopped_generation < current_gen blocks reopen even when receipts are gone.
        branch_unmarked = BranchRef(user_id=7, run_id="run-gc-unmarked", branch_id="b1")
        cu = store.claim_operation(branch_unmarked, 0, 0, "cu", "create", "fp-cu")
        store.reserve_capacity(cu.receipt_id, 0, 0, 1, 1, limits)
        store.mark_stop(
            cu.receipt_id,
            StopEvidence(operation_id=cu.receipt_id, runtime_stopped=False, resources_destroyed=False, not_created=True),
        )
        store.mark_refs_reconciled(cu.receipt_id)
        assert store.reclaim_completed_receipts(datetime.now(timezone.utc) + timedelta(days=2)) == 1
        conn = db._get_conn()
        with conn:
            conn.execute(
                "UPDATE acp_linked_branch_fences SET stopped_generation = 0 WHERE run_id = ?",
                (branch_unmarked.run_id,),
            )
        with pytest.raises(LinkedACPError) as exc_unmarked:
            store.claim_operation(branch_unmarked, 1, 0, "r-unmarked", "reopen", "fp-ru")
        assert exc_unmarked.value.code == "cleanup_pending"

        # Negative guard 2: active or unverified session for current_gen blocks reopen after receipt GC.
        with conn:
            conn.execute(
                "UPDATE acp_linked_branch_fences SET stopped_generation = 1 WHERE run_id = ?",
                (branch_unmarked.run_id,),
            )
        store.seed_linked_session(
            session_id="sess-ghost",
            user_id=7,
            run_id=branch_unmarked.run_id,
            branch_id=branch_unmarked.branch_id,
            generation=1,
            history_status="saved",
        )
        with pytest.raises(LinkedACPError) as exc_ghost_active:
            store.claim_operation(branch_unmarked, 1, 0, "r-ghost", "reopen", "fp-rg")
        assert exc_ghost_active.value.code == "cleanup_pending"

        # Negative guard 3: closed+verified session with unreleased reservation linked via session_id blocks reopen.
        with conn:
            conn.execute(
                "UPDATE sessions SET status = 'closed', linked_teardown_verified = 1 WHERE session_id = 'sess-ghost'"
            )
        other_branch = BranchRef(user_id=7, run_id="run-holder", branch_id="b-h")
        holder = store.claim_operation(other_branch, 0, 0, "ch", "create", "fp-ch")
        store.reserve_capacity(holder.receipt_id, 0, 0, 1, 1, limits)
        with conn:
            conn.execute(
                "UPDATE acp_linked_capacity_reservations SET session_id = 'sess-ghost' WHERE receipt_id = ?",
                (holder.receipt_id,),
            )
        with pytest.raises(LinkedACPError) as exc_unrel:
            store.claim_operation(branch_unmarked, 1, 0, "r-unrel", "reopen", "fp-rul")
        assert exc_unrel.value.code == "cleanup_pending"
    finally:
        db.close()


def test_record_runtime_binds_in_flight_create_when_stop_arrives_and_backfills_stop_sibling(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "race_bind_stop.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-race-1", branch_id="b1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-c1")
        stop = store.claim_operation(branch, 1, 0, "s1", "stop", "fp-s1")
        assert created.session_id is None
        assert stop.session_id is None

        # Initial create bind succeeds despite stop sibling, keeps runtime_state='stopping', and backfills stop.
        store.record_runtime(created.receipt_id, "sess-race", "owner-1", 1)
        saved_create = store.get_operation_by_id(created.receipt_id)
        saved_stop = store.get_operation_by_id(stop.receipt_id)
        assert saved_create is not None and saved_stop is not None
        assert saved_create.session_id == "sess-race"
        assert saved_create.owner_id == "owner-1"
        assert saved_create.epoch == 1
        assert saved_create.runtime_state == "stopping"
        assert saved_stop.session_id == "sess-race"

        # Stop sibling can no longer falsely claim not_created=True.
        with pytest.raises(LinkedACPError) as exc_nc:
            store.mark_stop(
                stop.receipt_id,
                StopEvidence(
                    operation_id=stop.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
        assert exc_nc.value.code == "stop_evidence_mismatch"

        # Once already bound, create cannot be re-bound while stopping.
        with pytest.raises(LinkedACPError) as exc_rebind:
            store.record_runtime(created.receipt_id, "sess-race", "owner-1", 2)
        assert exc_rebind.value.code == "invalid_operation_claim"

        # Also works when stop intent marked create 'stopping' without a stop receipt row yet.
        branch_intent = BranchRef(user_id=7, run_id="run-race-intent", branch_id="b1")
        c2 = store.claim_operation(branch_intent, 0, 0, "c2", "create", "fp-c2")
        conn = db._get_conn()
        with conn:
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET runtime_state = 'stopping' WHERE receipt_id = ?",
                (c2.receipt_id,),
            )
        store.record_runtime(c2.receipt_id, "sess-race-2", "owner-1", 1)
        saved_c2 = store.get_operation_by_id(c2.receipt_id)
        assert saved_c2 is not None
        assert saved_c2.session_id == "sess-race-2"
        assert saved_c2.runtime_state == "stopping"
    finally:
        db.close()


def test_claim_stop_on_already_verified_stopped_or_reclaimed_generation_completes_immediately(
    tmp_path: Path,
) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "race_stop_after_stopped.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _make_limits()

        # Case A: live stopped generation (1, 1, 0), refs_reconciled=0 -> stop completes with refs_reconciled=0.
        b_live = BranchRef(user_id=7, run_id="run-stop-live", branch_id="b1")
        c_live = store.claim_operation(b_live, 0, 0, "c1", "create", "fp-c1")
        store.record_runtime(c_live.receipt_id, "sess-live", "owner-1", 1)
        assert (
            store.mark_stop(
                c_live.receipt_id,
                StopEvidence(
                    operation_id=c_live.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        s_unrec = store.claim_operation(b_live, 1, 0, "s-unrec", "stop", "fp-su")
        assert s_unrec.state == "completed"
        assert s_unrec.runtime_state == "stopped"
        assert (s_unrec.runtime_stopped, s_unrec.resources_destroyed, s_unrec.not_created) == (True, True, False)
        assert s_unrec.refs_reconciled is False
        assert s_unrec.completed_at is not None

        # Once all existing receipts are reconciled, a new stop inherits refs_reconciled=1.
        store.mark_refs_reconciled(c_live.receipt_id)
        store.mark_refs_reconciled(s_unrec.receipt_id)
        s_rec = store.claim_operation(b_live, 1, 0, "s-rec", "stop", "fp-sr")
        assert s_rec.state == "completed"
        assert s_rec.runtime_state == "stopped"
        assert s_rec.refs_reconciled is True
        assert store.claim_operation(b_live, 1, 0, "r2", "reopen", "fp-r2").generation == 2

        # Case B: reclaimed not_created generation (latest_session_id is None) -> (0, 0, 1).
        b_nc = BranchRef(user_id=7, run_id="run-stop-gc-nc", branch_id="b1")
        c_nc = store.claim_operation(b_nc, 0, 0, "c-nc", "create", "fp-cnc")
        store.reserve_capacity(c_nc.receipt_id, 0, 0, 1, 1, limits)
        store.mark_stop(
            c_nc.receipt_id,
            StopEvidence(
                operation_id=c_nc.receipt_id, runtime_stopped=False, resources_destroyed=False, not_created=True
            ),
        )
        store.mark_refs_reconciled(c_nc.receipt_id)
        assert store.reclaim_completed_receipts(datetime.now(timezone.utc) + timedelta(days=2)) == 1
        s_gc_nc = store.claim_operation(b_nc, 1, 0, "s-gc-nc", "stop", "fp-sgcnc")
        assert s_gc_nc.state == "completed"
        assert s_gc_nc.runtime_state == "stopped"
        assert (s_gc_nc.runtime_stopped, s_gc_nc.resources_destroyed, s_gc_nc.not_created) == (False, False, True)
        assert s_gc_nc.refs_reconciled is True
        assert s_gc_nc.completed_at is not None

        # Case C: reclaimed created generation (latest_session_id is set) -> (1, 1, 0).
        b_gc = BranchRef(user_id=7, run_id="run-stop-gc-sess", branch_id="b1")
        c_gc = store.claim_operation(b_gc, 0, 0, "c-gc", "create", "fp-cgc")
        store.reserve_capacity(c_gc.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(c_gc.receipt_id, "sess-gc", "owner-1", 1)
        store.seed_linked_session(
            session_id="sess-gc",
            user_id=7,
            run_id=b_gc.run_id,
            branch_id=b_gc.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=128,
        )
        store.mark_stop(
            c_gc.receipt_id,
            StopEvidence(
                operation_id=c_gc.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False
            ),
        )
        store.mark_refs_reconciled(c_gc.receipt_id)
        # Reclaims both c_gc and Case B's post-GC s_gc_nc (via fence replay window fallback).
        assert store.reclaim_completed_receipts(datetime.now(timezone.utc) + timedelta(days=2)) == 2
        assert store.get_operation_by_id(s_gc_nc.receipt_id) is None
        assert store.get_operation_by_id(c_gc.receipt_id) is None
        s_gc = store.claim_operation(b_gc, 1, 0, "s-gc", "stop", "fp-sgc")
        assert s_gc.state == "completed"
        assert s_gc.runtime_state == "stopped"
        assert (s_gc.runtime_stopped, s_gc.resources_destroyed, s_gc.not_created) == (True, True, False)
        assert s_gc.refs_reconciled is True
        assert s_gc.completed_at is not None
    finally:
        db.close()


def test_mark_stop_rejects_contradictory_not_created_and_checks_prompt_owner_epoch(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "stop_evidence_gaps.db"))
    try:
        store = ACPLinkedStore(db)

        # Contradictory not_created + stopped/destroyed flags must be rejected even with no session_id.
        b_nc = BranchRef(user_id=7, run_id="run-nc-contradict", branch_id="b1")
        c_nc = store.claim_operation(b_nc, 0, 0, "c-nc", "create", "fp-cnc")
        for rt_stopped, res_destroyed in ((True, False), (False, True), (True, True)):
            with pytest.raises(LinkedACPError) as exc_bad:
                store.mark_stop(
                    c_nc.receipt_id,
                    StopEvidence(
                        operation_id=c_nc.receipt_id,
                        runtime_stopped=rt_stopped,
                        resources_destroyed=res_destroyed,
                        not_created=True,
                    ),
                )
            assert exc_bad.value.code == "stop_evidence_mismatch"

        # Generation-wide max epoch includes prompt siblings.
        b_ep = BranchRef(user_id=7, run_id="run-prompt-epoch", branch_id="b1")
        c_ep = store.claim_operation(b_ep, 0, 0, "c-ep", "create", "fp-cep")
        store.record_runtime(c_ep.receipt_id, "sess-ep", "owner-1", 1)
        p_ep = store.claim_operation(b_ep, 1, 0, "p-ep", "prompt", "fp-pep")
        store.record_runtime(p_ep.receipt_id, "sess-ep", "owner-2", 2)

        with pytest.raises(LinkedACPError) as exc_stale:
            store.mark_stop(
                c_ep.receipt_id,
                StopEvidence(
                    operation_id=c_ep.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
                owner_id="owner-1",
                epoch=1,
            )
        assert exc_stale.value.code == "stale_owner_epoch"

        with pytest.raises(LinkedACPError) as exc_owner:
            store.mark_stop(
                c_ep.receipt_id,
                StopEvidence(
                    operation_id=c_ep.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
                owner_id="owner-1",
                epoch=2,
            )
        assert exc_owner.value.code == "stop_evidence_mismatch"

        with pytest.raises(LinkedACPError) as exc_future:
            store.mark_stop(
                c_ep.receipt_id,
                StopEvidence(
                    operation_id=c_ep.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
                owner_id="owner-2",
                epoch=3,
            )
        assert exc_future.value.code == "stop_evidence_mismatch"

        assert (
            store.mark_stop(
                c_ep.receipt_id,
                StopEvidence(
                    operation_id=c_ep.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
                owner_id="owner-2",
                epoch=2,
            )
            is True
        )
    finally:
        db.close()


def test_is_session_teardown_verified_rejects_recovery_required_or_unstopped_receipt(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "verify_teardown.db"))
    try:
        store = ACPLinkedStore(db)
        branch = BranchRef(user_id=7, run_id="run-verify", branch_id="b1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-c1")
        store.record_runtime(created.receipt_id, "sess-v", "owner-1", 1)
        prompt = store.claim_operation(branch, 1, 0, "p1", "prompt", "fp-p1")
        store.seed_linked_session(
            session_id="sess-v",
            user_id=7,
            run_id=branch.run_id,
            branch_id=branch.branch_id,
            generation=1,
            history_status="saved",
        )
        conn = db._get_conn()
        with conn:
            conn.execute(
                "UPDATE sessions SET status = 'closed', linked_teardown_verified = 1 WHERE session_id = 'sess-v'"
            )
        # Inconsistent create still active -> must return False.
        assert store.is_session_teardown_verified("sess-v") is False

        # Create stopped, but prompt sibling is recovery_required -> must return False.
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
        store.mark_recovery_required(prompt.receipt_id)
        assert store.is_session_teardown_verified("sess-v") is False
        assert store.is_session_teardown_verified("sess-v", operation_id=created.receipt_id) is False

        # Once prompt is completed (no recovery_required), teardown verification returns True.
        with conn:
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET state = 'completed' WHERE receipt_id = ?",
                (prompt.receipt_id,),
            )
        assert store.is_session_teardown_verified("sess-v") is True
        assert store.is_session_teardown_verified("sess-v", operation_id=created.receipt_id) is True
    finally:
        db.close()


def test_seed_linked_session_validates_inputs_and_backfills_reservations_atomically(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "seed_validation.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _make_limits()
        bad_cases: list[dict[str, object]] = [
            {"session_id": "   "},
            {"user_id": -1},
            {"user_id": True},
            {"run_id": ""},
            {"branch_id": ""},
            {"generation": 0},
            {"generation": False},
            {"root_session_id": " "},
            {"history_status": "bogus"},
            {"history_bytes": -1},
            {"agent_type": ""},
        ]
        for override in bad_cases:
            kwargs: dict[str, object] = {
                "session_id": "sess-ok",
                "user_id": 7,
                "run_id": "run-seed",
                "branch_id": "b1",
                "generation": 1,
                "history_status": "saved",
                "history_bytes": 128,
                "agent_type": "custom",
            }
            kwargs.update(override)
            with pytest.raises(LinkedACPError) as exc_bad:
                store.seed_linked_session(**kwargs)  # type: ignore[arg-type]  # intentionally invalid input cases
            assert exc_bad.value.code == "invalid_operation_claim"
        assert db.get_session("sess-ok") is None

        branch = BranchRef(user_id=7, run_id="run-seed", branch_id="b1")
        created = store.claim_operation(branch, 0, 0, "c1", "create", "fp-c1")
        store.reserve_capacity(created.receipt_id, 256, 1, 1, 1, limits)
        seeded = store.seed_linked_session(
            session_id="sess-backfill",
            user_id=7,
            run_id=branch.run_id,
            branch_id=branch.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=256,
        )
        assert seeded["linked_run_id"] == branch.run_id
        conn = db._get_conn()
        res_sid = conn.execute(
            "SELECT session_id FROM acp_linked_capacity_reservations WHERE receipt_id = ?",
            (created.receipt_id,),
        ).fetchone()[0]
        assert res_sid == "sess-backfill"

        with pytest.raises(sqlite3.IntegrityError):
            store.seed_linked_session(
                session_id="sess-backfill",
                user_id=7,
                run_id=branch.run_id,
                branch_id=branch.branch_id,
                generation=1,
                history_status="saved",
                history_bytes=256,
            )
    finally:
        db.close()


def test_fast_completed_stop_allows_zero_cost_reserve_capacity_and_rejects_nonzero(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "fast_stop_reserve.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _make_limits(owner_receipts=4, global_receipts=8, owner_runtime_slots=2, global_runtime_slots=4)
        branch = BranchRef(user_id=7, run_id="run-fast-res", branch_id="b1")
        c1 = store.claim_operation(branch, 0, 0, "c1", "create", "fp-c1")
        store.reserve_capacity(c1.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(c1.receipt_id, "sess-1", "owner-1", 1)
        store.mark_stop(
            c1.receipt_id,
            StopEvidence(operation_id=c1.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
        )

        # Zero-cost (0, 0, 0, 0) and receipt-only (0, 0, 1, 0) reservations succeed on fast-completed stop receipts.
        s_zero = store.claim_operation(branch, 1, 0, "s-zero", "stop", "fp-sz")
        assert s_zero.state == "completed" and s_zero.runtime_state == "stopped"
        store.reserve_capacity(s_zero.receipt_id, 0, 0, 0, 0, limits)

        s_rcpt = store.claim_operation(branch, 1, 0, "s-rcpt", "stop", "fp-sr")
        assert s_rcpt.state == "completed" and s_rcpt.runtime_state == "stopped"
        store.reserve_capacity(s_rcpt.receipt_id, 0, 0, 1, 0, limits)

        conn = db._get_conn()
        for rid in (s_zero.receipt_id, s_rcpt.receipt_id):
            row = conn.execute(
                "SELECT runtime_released, storage_released, replay_window_seconds "
                "FROM acp_linked_capacity_reservations WHERE receipt_id = ?",
                (rid,),
            ).fetchone()
            assert row is not None
            assert int(row["runtime_released"]) == 1
            assert int(row["storage_released"]) == 1
            assert int(row["replay_window_seconds"]) == limits.receipt_replay_seconds
        assert store.capacity_usage(7)["owner_runtime_slots"] == 0

        # Non-zero bytes, copies, or runtime slots remain rejected.
        s_bad = store.claim_operation(branch, 1, 0, "s-bad", "stop", "fp-sb")
        for bad_args in ((64, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)):
            with pytest.raises(LinkedACPError) as exc_bad:
                store.reserve_capacity(s_bad.receipt_id, *bad_args, limits)
            assert exc_bad.value.code == "invalid_operation_claim"
    finally:
        db.close()


def test_post_gc_stop_receipt_reclaims_with_default_replay_window_fallback(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "post_gc_stop_reclaim.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _make_limits(receipt_replay_seconds=60)
        t0 = datetime.now(timezone.utc)
        branch = BranchRef(user_id=7, run_id="run-post-gc-win", branch_id="b1")
        c1 = store.claim_operation(branch, 0, 0, "c1", "create", "fp-c1")
        store.reserve_capacity(c1.receipt_id, 0, 0, 1, 1, limits)
        store.mark_stop(
            c1.receipt_id,
            StopEvidence(operation_id=c1.receipt_id, runtime_stopped=False, resources_destroyed=False, not_created=True),
        )
        store.mark_refs_reconciled(c1.receipt_id)
        conn = db._get_conn()
        with conn:
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET completed_at = ? WHERE receipt_id = ?",
                (t0.isoformat(), c1.receipt_id),
            )
        assert store.reclaim_completed_receipts(t0 + timedelta(seconds=120)) == 1
        assert store.get_operation_by_id(c1.receipt_id) is None

        # Late post-GC stop receipt has no reservation row; fence window fallback must hold then reclaim it.
        late_stop = store.claim_operation(branch, 1, 0, "late-stop", "stop", "fp-late")
        assert late_stop.state == "completed" and late_stop.runtime_state == "stopped"
        with conn:
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET completed_at = ? WHERE receipt_id = ?",
                ((t0 + timedelta(seconds=120)).isoformat(), late_stop.receipt_id),
            )
        assert store.reclaim_completed_receipts(t0 + timedelta(seconds=120)) == 0
        assert store.get_operation_by_id(late_stop.receipt_id) is not None
        assert store.reclaim_completed_receipts(t0 + timedelta(seconds=240)) == 1
        assert store.get_operation_by_id(late_stop.receipt_id) is None
    finally:
        db.close()


def test_post_gc_not_created_reopen_after_bound_gen_and_retained_session_binding(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "post_gc_stop_evidence.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _make_limits(receipt_replay_seconds=60)
        t0 = datetime.now(timezone.utc)

        # Branch A: Gen 1 binds sess-1 and is GC'd; Gen 2 reopen stops not_created=True and is GC'd.
        branch_a = BranchRef(user_id=7, run_id="run-nc-after-bound", branch_id="b1")
        c1 = store.claim_operation(branch_a, 0, 0, "c1", "create", "fp-c1")
        store.reserve_capacity(c1.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(c1.receipt_id, "sess-1", "owner-1", 1)
        store.seed_linked_session(
            session_id="sess-1",
            user_id=7,
            run_id=branch_a.run_id,
            branch_id=branch_a.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=128,
        )
        store.mark_stop(
            c1.receipt_id,
            StopEvidence(operation_id=c1.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
        )
        store.mark_refs_reconciled(c1.receipt_id)
        assert store.reclaim_completed_receipts(t0 + timedelta(days=2)) == 1

        r2 = store.claim_operation(branch_a, 1, 0, "r2", "reopen", "fp-r2")
        assert r2.generation == 2
        store.reserve_capacity(r2.receipt_id, 0, 0, 1, 1, limits)
        store.mark_stop(
            r2.receipt_id,
            StopEvidence(operation_id=r2.receipt_id, runtime_stopped=False, resources_destroyed=False, not_created=True),
        )
        store.mark_refs_reconciled(r2.receipt_id)
        assert store.reclaim_completed_receipts(t0 + timedelta(days=4)) == 1

        fence_a = store.get_branch_fence(branch_a)
        assert fence_a is not None
        assert fence_a["current_generation"] == 2
        assert fence_a["stopped_generation"] == 2
        assert fence_a["latest_session_id"] == "sess-1"
        assert int(fence_a["stopped_not_created"]) == 1

        late_stop_gen2 = store.claim_operation(branch_a, 2, 0, "late-stop-gen2", "stop", "fp-late-2")
        assert late_stop_gen2.state == "completed"
        assert late_stop_gen2.runtime_state == "stopped"
        assert (late_stop_gen2.runtime_stopped, late_stop_gen2.resources_destroyed, late_stop_gen2.not_created) == (
            False,
            False,
            True,
        )
        assert late_stop_gen2.session_id is None
        assert (
            store.mark_stop(
                late_stop_gen2.receipt_id,
                StopEvidence(
                    operation_id=late_stop_gen2.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
            is True
        )

        # Branch B: Gen 1 binds sess-ret, stops (1, 1, 0), and is receipt-GC'd while sess-ret stays retained.
        branch_b = BranchRef(user_id=7, run_id="run-retained-bind", branch_id="b1")
        cb = store.claim_operation(branch_b, 0, 0, "cb", "create", "fp-cb")
        store.reserve_capacity(cb.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(cb.receipt_id, "sess-ret", "owner-1", 1)
        store.seed_linked_session(
            session_id="sess-ret",
            user_id=7,
            run_id=branch_b.run_id,
            branch_id=branch_b.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=128,
        )
        store.mark_stop(
            cb.receipt_id,
            StopEvidence(operation_id=cb.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
        )
        store.mark_refs_reconciled(cb.receipt_id)
        # Reclaims both cb and Branch A's post-GC late_stop_gen2 (via fence replay window fallback).
        assert store.reclaim_completed_receipts(t0 + timedelta(days=2)) == 2
        assert store.get_operation_by_id(late_stop_gen2.receipt_id) is None
        assert store.get_operation_by_id(cb.receipt_id) is None
        assert db.get_session("sess-ret") is not None

        late_stop_ret = store.claim_operation(branch_b, 1, 0, "late-stop-retained", "stop", "fp-ret")
        assert late_stop_ret.state == "completed"
        assert late_stop_ret.runtime_state == "stopped"
        assert late_stop_ret.session_id == "sess-ret"
        assert (late_stop_ret.runtime_stopped, late_stop_ret.resources_destroyed, late_stop_ret.not_created) == (
            True,
            True,
            False,
        )
    finally:
        db.close()


def test_mark_stop_cascades_to_sibling_stop_receipts_for_recovery_and_concurrent_stops(tmp_path: Path) -> None:
    db = ACPSessionsDB(str(tmp_path / "acp_sibling_stops.db"))
    try:
        t0 = datetime.now(timezone.utc)
        store = ACPLinkedStore(db)
        limits = _make_limits(receipt_replay_seconds=60)

        # Case A: stop-1 fails into recovery_required; retry stop-2 completes teardown and settles stop-1.
        branch_a = BranchRef(user_id=7, run_id="run-sibling-stop-a", branch_id="b1")
        create_a = store.claim_operation(branch_a, 0, 0, "create-a", "create", "fp-create-a")
        store.reserve_capacity(create_a.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(create_a.receipt_id, "sess-a1", "owner-1", 1)
        store.seed_linked_session(
            session_id="sess-a1",
            user_id=7,
            run_id=branch_a.run_id,
            branch_id=branch_a.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=128,
        )
        stop_a1 = store.claim_operation(branch_a, 1, 0, "stop-a1", "stop", "fp-stop-a1")
        store.mark_recovery_required(stop_a1.receipt_id)
        stop_a2 = store.claim_operation(branch_a, 1, 0, "stop-a2", "stop", "fp-stop-a2")
        assert (
            store.mark_stop(
                stop_a2.receipt_id,
                StopEvidence(
                    operation_id=stop_a2.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        settled_a1 = store.get_operation_by_id(stop_a1.receipt_id)
        assert settled_a1 is not None
        assert settled_a1.state == "completed"
        assert settled_a1.runtime_state == "stopped"
        assert store.is_session_teardown_verified("sess-a1") is True
        reopen_a = store.claim_operation(branch_a, 1, 0, "reopen-a", "reopen", "fp-reopen-a")
        assert reopen_a.generation == 2

        # Case B: concurrent pending stop-1 and stop-2; settling stop-2 settles stop-1 so GC can reclaim.
        branch_b = BranchRef(user_id=7, run_id="run-sibling-stop-b", branch_id="b1")
        create_b = store.claim_operation(branch_b, 0, 0, "create-b", "create", "fp-create-b")
        store.reserve_capacity(create_b.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(create_b.receipt_id, "sess-b1", "owner-1", 1)
        store.seed_linked_session(
            session_id="sess-b1",
            user_id=7,
            run_id=branch_b.run_id,
            branch_id=branch_b.branch_id,
            generation=1,
            history_status="saved",
            history_bytes=128,
        )
        stop_b1 = store.claim_operation(branch_b, 1, 0, "stop-b1", "stop", "fp-stop-b1")
        stop_b2 = store.claim_operation(branch_b, 1, 0, "stop-b2", "stop", "fp-stop-b2")
        assert (
            store.mark_stop(
                stop_b2.receipt_id,
                StopEvidence(
                    operation_id=stop_b2.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
            )
            is True
        )
        settled_b1 = store.get_operation_by_id(stop_b1.receipt_id)
        assert settled_b1 is not None
        assert settled_b1.state == "completed"
        assert settled_b1.runtime_state == "stopped"
        assert store.is_session_teardown_verified("sess-b1") is True
        store.mark_refs_reconciled(create_b.receipt_id)
        store.mark_refs_reconciled(stop_b1.receipt_id)
        store.mark_refs_reconciled(stop_b2.receipt_id)
        assert store.reclaim_completed_receipts(t0 + timedelta(days=2)) == 3
    finally:
        db.close()
