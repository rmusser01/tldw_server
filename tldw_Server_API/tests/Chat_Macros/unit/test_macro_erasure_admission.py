"""Real macro runs must retain their accepted owner epoch through late output."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.Chat_Macros.branch_runner import BranchPromptResult
from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor
from tldw_Server_API.app.core.Chat_Macros.models import MacroDefinition
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.tests.Chat_Macros.unit.test_macro_repository import raw_db as raw_db
from tldw_Server_API.tests.Chat_Macros.unit.test_macro_repository import repo as repo

pytestmark = pytest.mark.unit


def test_macro_final_output_keeps_run_admission(raw_db, repo):
    """The repository refuses an output accepted before owner closure/reopen."""
    admitted = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="wrapup", macro_command="wrapup", normalized_args={}, admission=admitted
    )
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=admitted.epoch, conn=conn)
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        repo.store_final_output(run.run_id, final_output="late", final_output_format="markdown")
    assert repo.get_run(run.run_id).final_output is None


def test_existing_macro_final_output_crosses_closed_epoch(raw_db, repo):
    """Behavioral RED against the pre-admission API: late output must be refused."""
    admitted = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="wrapup", macro_command="wrapup", normalized_args={}, admission=admitted
    )
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=admitted.epoch, conn=conn)
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        repo.store_final_output(run.run_id, final_output="late", final_output_format="markdown")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error", "timeout", "cancel"])
async def test_held_branch_cannot_publish_after_close_and_reopen(raw_db, repo, outcome):
    """Actual executor completion cannot refill branch/final copies after closure."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class HeldRunner:
        async def run_branch(self, **kwargs):
            entered.set()
            await release.wait()
            if outcome == "error":
                raise RuntimeError("late private error")
            if outcome == "timeout":
                raise TimeoutError("late timeout")
            return BranchPromptResult(text="late private branch")

    definition = MacroDefinition(
        schema_version=1,
        name="one",
        command="one",
        execution={"retries_per_branch": 0},
        steps=[
            {"id": "one", "type": "branch_prompt", "output": "one", "prompt": "private prompt"},
        ],
    )
    admitted = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=admitted
    )
    executor = ChatMacroExecutor(repository=repo, macro_loader=lambda run: definition, branch_runner=HeldRunner())
    task = asyncio.create_task(executor.execute_run(run.run_id))
    await asyncio.wait_for(entered.wait(), timeout=10)
    if outcome == "cancel":
        repo.request_cancel(run.run_id)
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=admitted.epoch, conn=conn)
        repo.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    release.set()
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        await task
    reconstructed = ChatMacroExecutor(repository=repo, macro_loader=lambda run: definition, branch_runner=HeldRunner())
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        await reconstructed.execute_run(run.run_id)
    with raw_db.transaction() as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM chat_macro_run_branches WHERE run_id=?", (run.run_id,)).fetchone()[0]
            == 0
        )
    assert repo.get_run(run.run_id).final_output is None


def test_job_payload_owner_disagreement_is_rejected(raw_db):
    """A delivery cannot replace its canonical Job owner with public routing."""
    from tldw_Server_API.app.core.Chat_Macros.jobs import _validated_payload
    from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import encode_native_admission

    with pytest.raises((ValueError, ConflictError)):
        _validated_payload(
            {
                "domain": "chat_macros",
                "job_type": "chat_macro_run",
                "owner_user_id": "1",
                "payload": {
                    "macro_run_id": "run",
                    "user_id": "2",
                    "chat_admission_json": encode_native_admission(raw_db.capture_chat_write_admission()),
                },
            }
        )


def test_new_jobs_do_not_copy_normalized_arguments(tmp_path):
    """Actual Jobs persistence must not create a second prompt/argument copy."""
    from tldw_Server_API.app.core.Chat_Macros.jobs import enqueue_chat_macro_run_job
    from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    db = CharactersRAGDB(tmp_path / "canonical.db", client_id="1")
    try:
        repository = ChatMacroRepository(db)
        admission = db.capture_chat_write_admission()
        subject = FrozenChatSubject(1, "original-pool", "1", admission.owner_namespace_id)
        run = repository.create_run(
            user_id="1",
            macro_name="one",
            macro_command="one",
            normalized_args={"question": "private question"},
            admission=admission,
        )
        manager = JobManager(tmp_path / "macro-jobs.db")
        job = enqueue_chat_macro_run_job(
            repository=repository, subject=subject, macro_run_id=run.run_id, job_manager=manager,
        )
        stored = manager.get_job(job["id"])
        assert set(stored["payload"]) == {"macro_run_id", "chat_admission_json"}
        assert "private question" not in str(stored)
    finally:
        db.close_all_connections()


def test_erased_run_is_content_free_burned_and_fresh_run_succeeds(raw_db, repo):
    """Cleanup removes every derived run copy but retains an unreusable run key."""
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id,
        macro_name="private-name",
        macro_command="private",
        normalized_args={"prompt": "private"},
        context_snapshot={"messages": ["private"]},
        admission=original,
    )
    repo.upsert_branch(run.run_id, step_id="step", output_text="private", error_message="private")
    repo.store_final_output(run.run_id, final_output="private", final_output_format="markdown")
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=original.epoch, conn=conn)
        repo.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
        repo.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
        assert (
            conn.execute("SELECT COUNT(*) FROM chat_macro_run_branches WHERE run_id=?", (run.run_id,)).fetchone()[0]
            == 0
        )
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    burned = repo.get_run(run.run_id)
    assert "private" not in str(burned.model_dump())
    assert burned.erased_epoch == closed
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_run(
            run_id=run.run_id,
            user_id=raw_db.client_id,
            macro_name="again",
            macro_command="again",
            normalized_args={},
            admission=raw_db.capture_chat_write_admission(),
        )
    with pytest.raises(sqlite3.IntegrityError):
        with raw_db.transaction() as conn:
            conn.execute("DELETE FROM chat_macro_runs WHERE run_id=?", (run.run_id,))
    fresh = repo.create_run(
        user_id=raw_db.client_id,
        macro_name="fresh",
        macro_command="fresh",
        normalized_args={},
        admission=raw_db.capture_chat_write_admission(),
    )
    assert (
        repo.store_final_output(fresh.run_id, final_output="fresh", final_output_format="markdown").final_output
        == "fresh"
    )


def test_original_cannot_be_replaced_or_legacy_attributed(raw_db, repo):
    """Neither direct replacement nor a NULL legacy row gains current authority."""
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=original
    )
    with pytest.raises(sqlite3.IntegrityError):
        with raw_db.transaction() as conn:
            conn.execute("UPDATE chat_macro_runs SET chat_admission_json=NULL WHERE run_id=?", (run.run_id,))
    with raw_db.transaction() as conn:
        conn.execute(
            "INSERT INTO chat_macro_runs(run_id,user_id,macro_name,macro_command) VALUES(?,?,?,?)",
            ("legacy", raw_db.client_id, "private", "private"),
        )
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=original.epoch, conn=conn)
        with pytest.raises(ConflictError, match="native_owner_macro_legacy_attribution_required"):
            repo.mark_run_erased("legacy", closed_epoch=closed, conn=conn)
    assert repo.get_run("legacy").macro_name == "private"


def test_current_catalog_loss_is_not_self_healed(raw_db):
    """A lost immutable guard cannot be rebuilt as if burned authority survived."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    with raw_db.transaction() as conn:
        conn.execute("DROP TRIGGER chat_macro_identity_guard")
    with pytest.raises(Exception, match="native_owner_macro_catalog_invalid"):
        CharactersRAGDB(raw_db.db_path, client_id=raw_db.client_id)


def test_branch_sdk_read_refuses_original_after_closure(raw_db, repo):
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=original
    )
    repo.upsert_branch(run.run_id, step_id="one", output_text="private")
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=original.epoch, conn=conn)
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        repo.list_branches(run.run_id)


def test_sqlite_replace_cannot_reuse_burned_run_with_recursive_triggers_off(raw_db, repo):
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=original
    )
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=original.epoch, conn=conn)
        repo.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
        conn.execute("PRAGMA recursive_triggers=OFF")
        before = dict(conn.execute("SELECT * FROM chat_macro_runs WHERE run_id=?", (run.run_id,)).fetchone())
        with pytest.raises(sqlite3.IntegrityError, match="macro_run_burned"):
            conn.execute(
                "INSERT OR REPLACE INTO chat_macro_runs(run_id,user_id,macro_name,macro_command) VALUES(?,?,?,?)",
                (run.run_id, raw_db.client_id, "recreated", "recreated"),
            )
    assert (
        dict(raw_db.execute_query("SELECT * FROM chat_macro_runs WHERE run_id=?", (run.run_id,)).fetchone()) == before
    )
    assert repo.get_run(run.run_id).erased_epoch == closed


@pytest.mark.parametrize(
    "operation", ["pending", "cancelled", "failed", "exhausted", "status", "final", "post", "cancel"]
)
def test_all_repository_output_paths_refuse_stale_original(raw_db, repo, operation):
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=original
    )
    with raw_db.transaction() as conn:
        closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=original.epoch, conn=conn)
        raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        if operation in {"pending", "cancelled", "failed", "exhausted"}:
            repo.upsert_branch(
                run.run_id,
                step_id="late",
                status="failed" if operation == "exhausted" else operation,
                output_text="late",
                error_code=operation,
                error_message="private",
            )
        elif operation == "status":
            repo.update_run_status(run.run_id, status="failed", error_message="private")
        elif operation == "final":
            repo.store_final_output(run.run_id, final_output="private", final_output_format="markdown")
        elif operation == "post":
            repo.mark_final_posted(run.run_id, final_message_id="late", post_idempotency_key="late")
        else:
            repo.request_cancel(run.run_id)
    assert repo.get_run(run.run_id).status == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [False, True])
async def test_held_merge_cannot_republish_erased_branch_or_final(raw_db, repo, error):
    entered, release = asyncio.Event(), asyncio.Event()

    class Runner:
        async def run_branch(self, **kwargs):
            return BranchPromptResult(text="private branch")

    async def merge(**kwargs):
        entered.set()
        await release.wait()
        if error:
            raise RuntimeError("private merge error")
        return "private merged answer"

    definition = MacroDefinition(
        schema_version=1,
        name="one",
        command="one",
        steps=[{"id": "one", "type": "branch_prompt", "output": "one", "prompt": "private"}],
    )
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=original
    )
    executor = ChatMacroExecutor(
        repository=repo, macro_loader=lambda run: definition, branch_runner=Runner(), merge_runner=merge
    )
    task = asyncio.create_task(executor.execute_run(run.run_id))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        assert repo.list_branches(run.run_id)[0].output_text == "private branch"
        with raw_db.transaction() as conn:
            closed = raw_db.native_owners.close_admission(raw_db.client_id, expected_epoch=original.epoch, conn=conn)
            repo.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
            raw_db.native_owners.reopen_admission(raw_db.client_id, closed_epoch=closed, conn=conn)
    finally:
        release.set()
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        await task
    assert repo.get_run(run.run_id).final_output is None


def test_sqlite_macro_upgrade_preserves_legacy_and_native_evidence(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.tests.DB_Management.test_native_fork_transactions import owner

    path = tmp_path / "upgrade.db"
    with monkeypatch.context() as old:
        old.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 95)
        db = CharactersRAGDB(path, "alice")
    admission = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_forks.reserve_operation(
            owner(), "native_fork_v1", "original", "digest", {"retained": "before"}, admission=admission, conn=conn,
        )
        before = dict(conn.execute("SELECT * FROM native_chat_operations").fetchone())
        conn.execute(
            "INSERT INTO chat_macro_runs(run_id,user_id,macro_name,macro_command) VALUES ('legacy','alice','private','private')"
        )
        conn.execute(
            "INSERT INTO chat_macro_run_branches(branch_id,run_id,step_id,output_text) VALUES ('branch','legacy','one','private')"
        )
    db.close_all_connections()
    upgraded = CharactersRAGDB(path, "alice")
    try:
        with upgraded.transaction() as conn:
            assert dict(conn.execute("SELECT * FROM native_chat_operations").fetchone()) == before
            assert conn.execute(
                "SELECT version FROM db_schema_version WHERE schema_name=?", (CharactersRAGDB._SCHEMA_NAME,),
            ).fetchone()[0] == 96
        from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository

        repository = ChatMacroRepository(upgraded)
        assert repository.get_run("legacy").chat_admission_json is None
        with pytest.raises(ConflictError, match="native_owner_admission_required"):
            repository.get_publishable_run("legacy")
    finally:
        upgraded.close_all_connections()


@pytest.mark.parametrize(
    "version,fault", [(95, "table"), (95, "partial"), (96, "table"), (96, "guard"), (96, "unique")]
)
def test_sqlite_lost_authority_refuses_before_legacy_repair(tmp_path, monkeypatch, version, fault):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "damaged.db"
    with monkeypatch.context() as old:
        old.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", version)
        db = CharactersRAGDB(path, "alice")
    with db.transaction() as conn:
        if fault == "table":
            conn.execute("DROP TABLE chat_macro_run_branches")
            conn.execute("DROP TABLE chat_macro_runs")
        elif fault == "guard":
            conn.execute("DROP TRIGGER chat_macro_identity_guard")
        elif fault == "unique":
            conn.execute("DROP INDEX idx_chat_macro_runs_run_post_idempotency_key_unique")
        else:
            conn.execute("ALTER TABLE chat_macro_runs ADD COLUMN chat_admission_json TEXT")
        before = [tuple(row) for row in conn.execute("SELECT * FROM sqlite_master ORDER BY type,name")]
    db.close_all_connections()
    with pytest.raises(Exception, match="native_owner_macro_catalog_invalid"):
        CharactersRAGDB(path, "alice")
    with sqlite3.connect(path) as conn:
        assert list(conn.execute("SELECT * FROM sqlite_master ORDER BY type,name")) == before
        assert (
            conn.execute(
                "SELECT version FROM db_schema_version WHERE schema_name=?", (CharactersRAGDB._SCHEMA_NAME,)
            ).fetchone()[0]
            == version
        )


def test_already_open_repository_reports_bounded_lost_catalog(raw_db, repo):
    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id, macro_name="one", macro_command="one", normalized_args={}, admission=original
    )
    with raw_db.transaction() as conn:
        conn.execute("DROP TABLE chat_macro_run_branches")
        conn.execute("DROP TABLE chat_macro_runs")
    with pytest.raises(ConflictError, match="native_owner_macro_catalog_invalid"):
        repo.store_final_output(run.run_id, final_output="late", final_output_format="markdown")


def test_service_availability_refuses_lost_macro_authority(raw_db, repo):
    """Service construction must qualify authority, not only table availability."""
    repo.ensure_ready()
    with raw_db.transaction() as conn:
        conn.execute("DROP TRIGGER chat_macro_identity_guard")
    with pytest.raises(ConflictError, match="native_owner_macro_catalog_invalid"):
        repo.ensure_ready()


def test_final_output_return_refuses_owner_closed_after_update(raw_db, repo, monkeypatch):
    """Hold the actual return reader after commit, then advance the real owner."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    original = raw_db.capture_chat_write_admission()
    run = repo.create_run(
        user_id=raw_db.client_id,
        macro_name="one",
        macro_command="one",
        normalized_args={},
        admission=original,
    )
    other = CharactersRAGDB(raw_db.db_path, client_id=raw_db.client_id)
    entered, release = Event(), Event()
    actual_reader = repo.get_run
    actual_publishable_reader = repo.get_publishable_run
    reads = 0
    held = False

    def hold_once():
        nonlocal held
        if not held:
            held = True
            entered.set()
            assert release.wait(timeout=10)

    def held_actual_reader(run_id):
        nonlocal reads
        reads += 1
        if reads == 2:
            hold_once()
        return actual_reader(run_id)

    def held_publishable_reader(run_id, *, admission=None):
        hold_once()
        return actual_publishable_reader(run_id, admission=admission)

    def store():
        try:
            return repo.store_final_output(run.run_id, final_output="private final", final_output_format="markdown")
        finally:
            raw_db.close_connection()

    monkeypatch.setattr(repo, "get_run", held_actual_reader)
    monkeypatch.setattr(repo, "get_publishable_run", held_publishable_reader)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(store)
            try:
                assert entered.wait(timeout=10)
                with other.transaction() as conn:
                    assert (
                        conn.execute(
                            "SELECT final_output FROM chat_macro_runs WHERE run_id=?", (run.run_id,)
                        ).fetchone()[0]
                        == "private final"
                    )
                    closed = other.native_owners.close_admission(
                        other.client_id, expected_epoch=original.epoch, conn=conn
                    )
                    other.native_owners.reopen_admission(other.client_id, closed_epoch=closed, conn=conn)
            finally:
                release.set()
            with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
                future.result(timeout=10)
        assert actual_reader(run.run_id).final_output == "private final"
    finally:
        other.close_connection()


@pytest.mark.integration
def test_postgres_branch_guard_respects_in_flight_parent_erasure(pg_database_config, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    from time import monotonic, sleep

    from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(tmp_path / "macro-race.db", "1", backend=backend)
    repo = ChatMacroRepository(db)
    writer_pids = Queue()

    def write_branch():
        with chacha_operation(independent=True), db.transaction() as conn:
            writer_pids.put(conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"])
            conn.execute(
                "INSERT INTO chat_macro_run_branches(branch_id,run_id,step_id) VALUES ('delayed-step',?,'late')",
                (run.run_id,),
            )

    try:
        with chacha_operation(independent=True):
            token = db.capture_chat_write_admission()
            run = repo.create_run(
                user_id="1", macro_name="summary", macro_command="summary", normalized_args={}, admission=token,
            )
            with db.transaction() as conn:
                closed = db.native_owners.close_admission("1", expected_epoch=token.epoch, conn=conn)
        with ThreadPoolExecutor(max_workers=1) as executor:
            with chacha_operation(independent=True), db.transaction() as erasing:
                erasing_pid = erasing.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
                repo.mark_run_erased(run.run_id, closed_epoch=closed, conn=erasing)
                writer = executor.submit(write_branch)
                writer_pid = writer_pids.get(timeout=10)
                deadline = monotonic() + 10
                while not writer.done():
                    blockers = erasing.execute("SELECT pg_blocking_pids(?) AS pids", (writer_pid,)).fetchone()["pids"]
                    if erasing_pid in blockers:
                        break
                    assert monotonic() < deadline, "The branch writer neither rejected nor waited for the parent."
                    sleep(0.02)
            with pytest.raises(DatabaseError):
                writer.result(timeout=10)
        with chacha_operation(independent=True), db.transaction() as conn:
            assert conn.execute(
                "SELECT 1 FROM chat_macro_run_branches WHERE run_id=?", (run.run_id,),
            ).fetchone() is None
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
