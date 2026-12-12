from __future__ import annotations

from importlib import import_module
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import MacroContextSnapshot
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup

pytestmark = pytest.mark.unit


def _jobs_module():
    try:
        return import_module("tldw_Server_API.app.core.Chat_Macros.jobs")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Chat macro jobs module is missing: {exc}")
    except ImportError as exc:
        pytest.fail(f"Chat macro jobs module imports are not usable: {exc}")


class _FakeJobManager:
    def __init__(self) -> None:
        self.created: dict[str, Any] | None = None

    def create_job(self, **kwargs: Any) -> dict[str, Any]:
        self.created = kwargs
        return {"id": 17, **kwargs}


def test_enqueue_chat_macro_run_job_uses_chat_macro_domain_type_and_minimal_payload(
    monkeypatch: pytest.MonkeyPatch,
    chat_db,
) -> None:
    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    admission = chat_db.capture_chat_write_admission()
    subject = FrozenChatSubject(42, "test-pool", "42", admission.owner_namespace_id)
    run = repository.create_run(
        run_id="run-1",
        user_id="42",
        macro_name="one",
        macro_command="one",
        normalized_args={},
        admission=admission,
    )
    fake_manager = _FakeJobManager()
    monkeypatch.delenv("CHAT_MACROS_JOBS_QUEUE", raising=False)

    created = jobs.enqueue_chat_macro_run_job(
        macro_run_id="run-1",
        repository=repository,
        subject=subject,
        job_manager=fake_manager,
    )

    assert created["id"] == 17
    assert fake_manager.created == {
        "domain": jobs.CHAT_MACROS_DOMAIN,
        "queue": "default",
        "job_type": jobs.CHAT_MACROS_JOB_TYPE,
        "payload": {
            "macro_run_id": "run-1",
            "chat_admission_json": run.chat_admission_json,
        },
        "owner_user_id": "42",
        "priority": 5,
        "max_retries": 1,
        "idempotency_key": "chat_macro_run:run-1",
        "chat_copy_admission": ChatCopyAuthority(subject, admission),
    }


def test_chat_macro_jobs_queue_uses_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = _jobs_module()
    monkeypatch.setenv("CHAT_MACROS_JOBS_QUEUE", "high")

    assert jobs.chat_macro_jobs_queue() == "high"


@pytest.mark.asyncio
async def test_production_branch_runner_dispatches_bounded_context_to_chat_service() -> None:
    jobs = _jobs_module()
    captured: dict[str, Any] = {}

    async def fake_chat_call(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "choices": [{"message": {"content": "Branch answer"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        }

    runner = jobs.ChatMacroLLMBranchRunner(chat_call=fake_chat_call)
    result = await runner.run_branch(
        prompt="Extract decisions.",
        snapshot=MacroContextSnapshot(
            messages=[
                {"id": "1", "role": "user", "excerpt": "Ship the parser."},
                {"id": "2", "role": "assistant", "excerpt": "Agreed."},
            ]
        ),
        model_selection={"api_provider": "openai", "model": "gpt-test"},
    )

    assert result.status == "completed"
    assert result.text == "Branch answer"
    assert result.usage == {"prompt_tokens": 12, "completion_tokens": 4}
    assert captured["api_provider"] == "openai"
    assert captured["model"] == "gpt-test"
    assert captured["stream"] is False
    assert "Ship the parser." in captured["messages"][0]["content"]
    assert "Extract decisions." in captured["messages"][0]["content"]


def test_job_executor_uses_production_branch_runner_by_default(chat_db: CharactersRAGDB) -> None:
    jobs = _jobs_module()

    executor = jobs.build_chat_macro_executor(chat_db=chat_db, user_id="42")

    assert isinstance(executor.branch_runner, jobs.ChatMacroLLMBranchRunner)


@pytest.mark.asyncio
async def test_handle_chat_macro_job_rejects_wrong_domain_or_type() -> None:
    jobs = _jobs_module()
    valid_payload = {
        "macro_run_id": "run-1",
        "user_id": "42",
        "macro_digest": "digest-1",
        "normalized_args": {},
    }

    with pytest.raises(ValueError, match="unsupported_chat_macro_job"):
        await jobs.handle_chat_macro_job(
            {
                "id": 1,
                "domain": "other",
                "job_type": jobs.CHAT_MACROS_JOB_TYPE,
                "payload": valid_payload,
            }
        )

    with pytest.raises(ValueError, match="unsupported_chat_macro_job"):
        await jobs.handle_chat_macro_job(
            {
                "id": 2,
                "domain": jobs.CHAT_MACROS_DOMAIN,
                "job_type": "other",
                "payload": valid_payload,
            }
        )


async def _configured_delivery(setup, tmp_path):
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService
    from tldw_Server_API.app.core.Chat_Macros.storage import ChatMacroStorage
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    jobs = _jobs_module()
    db = setup["db"]
    repository = ChatMacroRepository(db)
    service = ChatMacrosService(
        user_id=db.client_id,
        repository=repository,
        storage=ChatMacroStorage(DatabasePaths.get_user_base_directory(setup["user_id"])),
    )
    item = service.create_macro(
        "one",
        "schema_version: 1\nname: one\ncommand: one\nsteps:\n  - id: one\n    type: branch_prompt\n    output: one\n    prompt: private\n",
    )
    admission = db.capture_chat_write_admission()
    subject = await AuthnzNativeStorageRepo(setup["pool"]).resolve_original_chat_subject(
        client_id=db.client_id, owner_namespace_id=admission.owner_namespace_id,
    )
    run = repository.create_run(
        user_id=db.client_id,
        macro_name=item.name,
        macro_command=item.command,
        macro_digest=item.digest,
        normalized_args={},
        admission=admission,
    )
    manager = JobManager(tmp_path / "delivery.db")
    job = jobs.enqueue_chat_macro_run_job(
        repository=repository, subject=subject, macro_run_id=run.run_id, job_manager=manager,
    )
    return repository, run, manager, manager.get_job(job["id"])


@pytest.mark.asyncio
async def test_handle_chat_macro_job_loads_user_db_and_executes_macro_run(sqlite_receipt_setup, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Chat_Macros.branch_runner import BranchPromptResult

    jobs = _jobs_module()
    repository, run, _manager, job = await _configured_delivery(sqlite_receipt_setup, tmp_path)
    build = jobs.build_chat_macro_executor

    class Runner:
        async def run_branch(self, **kwargs):
            return BranchPromptResult(text="controlled answer")

    monkeypatch.setattr(jobs, "build_chat_macro_executor", lambda **kwargs: build(**kwargs, branch_runner=Runner()))
    result = await jobs.handle_chat_macro_job(job)
    assert result == {"macro_run_id": run.run_id, "status": "completed"}
    assert repository.list_branches(run.run_id)[0].output_text == "controlled answer"


@pytest.mark.asyncio
async def test_handle_chat_macro_job_marks_run_failed_on_unexpected_executor_error(
    sqlite_receipt_setup, tmp_path, monkeypatch
):
    jobs = _jobs_module()
    repository, run, _manager, job = await _configured_delivery(sqlite_receipt_setup, tmp_path)
    build = jobs.build_chat_macro_executor

    def failing_executor(**kwargs):
        executor = build(**kwargs)

        async def fail(run_id):
            raise RuntimeError("unexpected execution failure")

        executor.execute_run = fail
        return executor

    monkeypatch.setattr(jobs, "build_chat_macro_executor", failing_executor)
    with pytest.raises(RuntimeError, match="unexpected execution failure"):
        await jobs.handle_chat_macro_job(job)
    failed = repository.get_run(run.run_id)
    assert failed.status == "failed"
    assert failed.error_code == "unexpected_execution_error"


@pytest.mark.asyncio
async def test_should_cancel_chat_macro_job_finalizes_job_and_marks_run_cancelled(sqlite_receipt_setup, tmp_path):
    jobs = _jobs_module()
    repository, run, manager, job = await _configured_delivery(sqlite_receipt_setup, tmp_path)
    manager.cancel_job(job["id"], reason="user requested")
    assert await jobs.should_cancel_chat_macro_job(job, job_manager=manager)
    assert repository.get_run(run.run_id).status == "cancelled"
    assert manager.get_job(job["id"])["status"] == "cancelled"


@pytest.mark.asyncio
async def test_should_cancel_chat_macro_job_refuses_legacy_payload(sqlite_receipt_setup, tmp_path):
    jobs = _jobs_module()
    repository, run, manager, job = await _configured_delivery(sqlite_receipt_setup, tmp_path)
    manager.cancel_job(job["id"], reason="requested")
    job["payload"] = {"macro_run_id": run.run_id}
    with pytest.raises(ValueError, match="invalid_chat_macro_job_payload"):
        await jobs.should_cancel_chat_macro_job(job, job_manager=manager)
    assert repository.get_run(run.run_id).status == "pending"


@pytest.fixture
def chat_db(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "chat-macro-jobs.db"), client_id="42", owner_user_id="42")
    try:
        yield db
    finally:
        db.close_connection()


def _conversation_id(db: CharactersRAGDB) -> str:
    character_id = db.add_character_card(
        {
            "name": "Macro Jobs Assistant",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": "42",
        }
    )
    assert character_id
    conversation_id = db.add_conversation(
        {
            "character_id": character_id,
            "title": "Macro Jobs Conversation",
            "client_id": "42",
        }
    )
    assert conversation_id
    return str(conversation_id)


def test_post_chat_macro_final_output_persists_visible_assistant_message_with_metadata(
    chat_db: CharactersRAGDB,
) -> None:
    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    repository.ensure_ready()
    conversation_id = _conversation_id(chat_db)
    run = repository.create_run(
        admission=chat_db.capture_chat_write_admission(),
        run_id="run-1",
        user_id="42",
        macro_name="wrapup",
        macro_command="wrapup",
        macro_source="builtin",
        macro_version=1,
        macro_digest="digest-1",
        normalized_args={"preset": "dev_handoff"},
        status="completed",
        surface="chat",
        conversation_id=conversation_id,
        output_profile="default",
    )

    message_id = jobs.post_chat_macro_final_output(
        chat_db=chat_db,
        repository=repository,
        run_id=run.run_id,
        final_output="Final wrapup.",
        post_idempotency_key="chat_macro:run-1:final",
    )

    messages = chat_db.get_messages_for_conversation(conversation_id)
    assert [message["id"] for message in messages] == [message_id]
    assert messages[0]["sender"] == "assistant"
    assert messages[0]["content"] == "Final wrapup."
    metadata = chat_db.get_message_metadata(str(message_id))
    assert metadata is not None
    assert metadata["extra"]["chat_macro"] == {
        "run_id": "run-1",
        "name": "wrapup",
        "command": "wrapup",
        "status": "completed",
        "detail_url": "/api/v1/chat/macros/runs/run-1",
        "output_profile": "default",
        "post_idempotency_key": "chat_macro:run-1:final",
    }


def test_post_chat_macro_final_output_without_conversation_is_a_noop(
    chat_db: CharactersRAGDB,
) -> None:
    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    run = repository.create_run(
        admission=chat_db.capture_chat_write_admission(),
        run_id="run-without-conversation",
        user_id="42",
        macro_name="wrapup",
        macro_command="wrapup",
        macro_source="builtin",
        macro_version=1,
        macro_digest="digest-1",
        normalized_args={},
        status="completed",
        surface="rest",
        output_profile="default",
    )

    message_id = jobs.post_chat_macro_final_output(
        chat_db=chat_db,
        repository=repository,
        run_id=run.run_id,
        final_output="Final wrapup.",
        post_idempotency_key="chat_macro:run-without-conversation:final",
    )

    assert message_id == ""


def test_duplicate_chat_macro_postback_reuses_existing_message_for_idempotency_key(
    chat_db: CharactersRAGDB,
) -> None:
    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    repository.ensure_ready()
    conversation_id = _conversation_id(chat_db)
    run = repository.create_run(
        admission=chat_db.capture_chat_write_admission(),
        run_id="run-2",
        user_id="42",
        macro_name="wrapup",
        macro_command="wrapup",
        macro_source="builtin",
        macro_version=1,
        macro_digest="digest-1",
        normalized_args={},
        status="completed",
        surface="chat",
        conversation_id=conversation_id,
        output_profile="default",
    )

    first_id = jobs.post_chat_macro_final_output(
        chat_db=chat_db,
        repository=repository,
        run_id=run.run_id,
        final_output="Final wrapup.",
        post_idempotency_key="chat_macro:run-2:final",
    )
    second_id = jobs.post_chat_macro_final_output(
        chat_db=chat_db,
        repository=repository,
        run_id=run.run_id,
        final_output="Final wrapup again.",
        post_idempotency_key="chat_macro:run-2:final",
    )

    messages = chat_db.get_messages_for_conversation(conversation_id)
    assert second_id == first_id
    assert len(messages) == 1
    assert messages[0]["content"] == "Final wrapup."


def test_postback_metadata_retry_reuses_created_message(
    chat_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    conversation_id = _conversation_id(chat_db)
    run = repository.create_run(
        admission=chat_db.capture_chat_write_admission(),
        run_id="run-metadata-retry",
        user_id="42",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
        status="completed",
        conversation_id=conversation_id,
    )
    original_add_metadata = chat_db.add_message_metadata
    attempts = 0

    def fail_once(message_id: str, *args: Any, **kwargs: Any) -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return False
        return original_add_metadata(message_id, *args, **kwargs)

    monkeypatch.setattr(chat_db, "add_message_metadata", fail_once)

    with pytest.raises(jobs.MacroStorageError, match="metadata"):
        jobs.post_chat_macro_final_output(
            chat_db=chat_db,
            repository=repository,
            run_id=run.run_id,
            final_output="Final wrapup.",
            post_idempotency_key="chat_macro:run-metadata-retry:final",
        )
    message_id = jobs.post_chat_macro_final_output(
        chat_db=chat_db,
        repository=repository,
        run_id=run.run_id,
        final_output="Final wrapup.",
        post_idempotency_key="chat_macro:run-metadata-retry:final",
    )

    messages = chat_db.get_messages_for_conversation(conversation_id)
    assert len(messages) == 1
    assert message_id == str(messages[0]["id"])
    metadata = chat_db.get_message_metadata(message_id)
    assert metadata is not None
    assert metadata["extra"]["chat_macro"]["run_id"] == run.run_id


def test_postback_marker_failure_rolls_back_visible_message(chat_db, monkeypatch):
    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    conversation_id = _conversation_id(chat_db)
    run = repository.create_run(
        admission=chat_db.capture_chat_write_admission(),
        run_id="run-marker-retry",
        user_id="42",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
        status="completed",
        conversation_id=conversation_id,
    )
    original = repository.mark_final_posted

    def fail_marker(*args, **kwargs):
        raise RuntimeError("marker unavailable")

    monkeypatch.setattr(repository, "mark_final_posted", fail_marker)
    kwargs = {
        "chat_db": chat_db,
        "repository": repository,
        "run_id": run.run_id,
        "final_output": "Final wrapup.",
        "post_idempotency_key": "marker-retry",
    }
    with pytest.raises(RuntimeError, match="marker unavailable"):
        jobs.post_chat_macro_final_output(**kwargs)
    assert chat_db.get_messages_for_conversation(conversation_id) == []
    monkeypatch.setattr(repository, "mark_final_posted", original)
    message_id = jobs.post_chat_macro_final_output(**kwargs)
    assert [row["id"] for row in chat_db.get_messages_for_conversation(conversation_id)] == [message_id]


def test_postback_rejects_repository_using_another_database(chat_db):
    jobs = _jobs_module()
    with pytest.raises(jobs.MacroStorageError, match="same database"):
        jobs.post_chat_macro_final_output(
            chat_db=chat_db,
            repository=ChatMacroRepository(object()),
            run_id="run",
            final_output="answer",
            post_idempotency_key="key",
        )


@pytest.mark.asyncio
async def test_worker_fallback_preserves_original_conflict_after_executor_error(
    sqlite_receipt_setup, tmp_path, monkeypatch
):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    jobs = _jobs_module()
    repository, run, _manager, job = await _configured_delivery(sqlite_receipt_setup, tmp_path)
    build = jobs.build_chat_macro_executor
    db = repository.db
    original = repository.original_admission(run)

    def failing_executor(**kwargs):
        executor = build(**kwargs)

        async def fail(run_id):
            with db.transaction() as conn:
                closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
                db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
            raise RuntimeError("late executor failure")

        executor.execute_run = fail
        return executor

    monkeypatch.setattr(jobs, "build_chat_macro_executor", failing_executor)
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        await jobs.handle_chat_macro_job(job)
    assert repository.get_run(run.run_id).error_message is None


def test_duplicate_postback_cannot_republish_existing_message_after_reopen(chat_db):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    conversation_id = _conversation_id(chat_db)
    original = chat_db.capture_chat_write_admission()
    run = repository.create_run(
        user_id=chat_db.client_id,
        macro_name="one",
        macro_command="one",
        normalized_args={},
        conversation_id=conversation_id,
        status="completed",
        admission=original,
    )
    kwargs = {
        "chat_db": chat_db,
        "repository": repository,
        "run_id": run.run_id,
        "final_output": "private answer",
        "post_idempotency_key": "same-key",
    }
    first = jobs.post_chat_macro_final_output(**kwargs)
    with chat_db.transaction() as conn:
        closed = chat_db.native_owners.close_admission(chat_db.client_id, expected_epoch=original.epoch, conn=conn)
        chat_db.native_owners.reopen_admission(chat_db.client_id, closed_epoch=closed, conn=conn)
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        jobs.post_chat_macro_final_output(**kwargs)
    assert repository.get_run(run.run_id).final_message_id == first


@pytest.mark.asyncio
@pytest.mark.parametrize("already_posted", [False, True])
async def test_actual_final_post_after_graph_and_run_erasure_cannot_recreate(chat_db, already_posted):
    from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    jobs = _jobs_module()
    repository = ChatMacroRepository(chat_db)
    conversation_id = _conversation_id(chat_db)
    original = chat_db.capture_chat_write_admission()
    run = repository.create_run(
        user_id=chat_db.client_id,
        macro_name="one",
        macro_command="one",
        normalized_args={},
        conversation_id=conversation_id,
        status="completed",
        admission=original,
    )
    repository.store_final_output(run.run_id, final_output="private final", final_output_format="markdown")
    if already_posted:
        jobs.post_chat_macro_final_output(
            chat_db=chat_db,
            repository=repository,
            run_id=run.run_id,
            final_output="private final",
            post_idempotency_key=f"chat_macro:{run.run_id}:final",
        )

    def late_post(**kwargs):
        with chat_db.transaction() as conn:
            closed = chat_db.native_owners.close_admission(chat_db.client_id, expected_epoch=original.epoch, conn=conn)
            repository.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
            # This is exact test-owned graph cleanup, not an owner-wide erasure implementation.
            conn.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
            chat_db.native_owners.reopen_admission(chat_db.client_id, closed_epoch=closed, conn=conn)
        return jobs.post_chat_macro_final_output(chat_db=chat_db, repository=repository, **kwargs)

    executor = ChatMacroExecutor(
        repository=repository, macro_loader=lambda run: None, branch_runner=None, post_back=late_post
    )
    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        await executor.execute_run(run.run_id)
    assert chat_db.get_conversation_by_id(conversation_id) is None
    assert repository.get_run(run.run_id).final_output is None
