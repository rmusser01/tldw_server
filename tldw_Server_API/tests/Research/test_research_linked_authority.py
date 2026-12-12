"""Trusted linked Research intake and recovery run through actual stores and Jobs."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import ExitStack, closing, suppress
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions, research_runs
from tldw_Server_API.app.api.v1.schemas.research_runs_schemas import ResearchRunCreateRequest
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    decode_native_admission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.content_backend import clear_cached_backend
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Research import jobs_worker
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
from tldw_Server_API.app.core.Research.phase_dispatch import new_phase_dispatch
from tldw_Server_API.app.core.Research.phase_jobs import dispatch_pending_phase
from tldw_Server_API.app.core.Research.service import ResearchService
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import bind, complete, persisted_receipt, qualify
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user
from tldw_Server_API.tests.Research.test_research_jobs_worker import _seed_packaging_artifacts

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def target(request, sqlite_receipt_setup, tmp_path, monkeypatch):
    postgres = getattr(request, "param", None) == "postgres"
    # The isolated PostgreSQL fixture can take several minutes to initialize ChaCha.
    runtime = ChaChaRuntimeManager(init_timeout_secs=600 if postgres else 30)
    monkeypatch.setattr(provider, "get_chacha_runtime", lambda: runtime)
    pool = sqlite_receipt_setup["pool"]
    user_id = sqlite_receipt_setup["user_id"]
    try:
        if postgres:
            config = request.getfixturevalue("pg_database_config")
            monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
            for key in ("host", "port", "user", "password", "database"):
                monkeypatch.setenv("TLDW_CONTENT_PG_" + key.upper(), str(getattr(config, "pg_" + key)))
            monkeypatch.delenv("TLDW_CONTENT_PG_DSN", raising=False)
            clear_cached_backend()
            user_id = await ensure_test_user(pool, "research-pg-subject", "research-pg-subject@example.test")
        with scoped_context(user_id=user_id, is_admin=False):
            chat = await provider.get_chacha_db_for_owner(user_id) if postgres else sqlite_receipt_setup["db"]
            chat_id = chat.add_conversation({"character_id": 1, "title": "Origin"})
            chat.close_connection()
            token = (
                await provider.capture_owner_chat_write_admission(user_id, chat)
                if postgres
                else chat.capture_chat_write_admission()
            )
            subject = await AuthnzNativeStorageRepo(pool).resolve_original_chat_subject(
                client_id=token.client_id,
                owner_namespace_id=token.owner_namespace_id,
            )
            db = ResearchSessionsDB(tmp_path / "research.db")
            manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
            service = ResearchService(
                research_db_path=tmp_path / "research.db",
                outputs_dir=tmp_path / "outputs",
                job_manager=manager,
            )
            yield SimpleNamespace(
                user_id=user_id,
                chat=chat,
                chat_id=chat_id,
                token=token,
                subject=subject,
                db=db,
                manager=manager,
                service=service,
                path=tmp_path,
                setup={"pool": pool, "user_id": user_id},
            )
    finally:
        runtime.close_all()
        runtime.shutdown_executor()
        if postgres:
            clear_cached_backend()


async def _assert_linked_endpoint_persists_original(target, monkeypatch):
    receipts = []
    create_job = target.manager.create_job

    def inspect_before_enqueue(**kwargs):
        receipt = target.db.get_chat_handoff(kwargs["payload"]["session_id"])
        receipts.append((receipt.chat_admission_json, receipt.chat_subject_json))
        return create_job(**kwargs)

    monkeypatch.setattr(target.manager, "create_job", inspect_before_enqueue)
    result = await research_runs.create_research_run(
        payload=ResearchRunCreateRequest.model_validate(
            {
                "query": "Bound to original",
                "chat_handoff": {
                    "chat_id": target.chat_id,
                    "launch_message_id": "launch",
                    "chat_admission_json": '{"forged":true}',
                    "chat_subject_json": '{"user_id":999}',
                },
            }
        ),
        current_user=SimpleNamespace(id=target.user_id),
        service=target.service,
    )
    assert receipts == [(encode_native_admission(target.token), _subject_json(target))]
    receipt = target.db.get_chat_handoff(result.id)
    assert decode_native_admission(receipt.chat_admission_json, expected_client_id=str(target.user_id)) == target.token
    loaded = await research_runs.get_research_run(
        session_id=result.id, current_user=SimpleNamespace(id=target.user_id), service=target.service
    )
    assert loaded.chat_id == target.chat_id
    chat = target.chat.get_conversation_by_id(target.chat_id)
    target.chat.soft_delete_conversation(target.chat_id, expected_version=chat["version"])
    loaded = await research_runs.get_research_run(
        session_id=result.id, current_user=SimpleNamespace(id=target.user_id), service=target.service
    )
    assert loaded.chat_id is None
    return result


async def test_linked_endpoint_persists_trusted_original_before_jobs(target, monkeypatch):
    await _assert_linked_endpoint_persists_original(target, monkeypatch)


async def test_linked_intake_holds_chat_writer_through_research_commit_only(target, monkeypatch):
    def another_writer_can_enter():
        with closing(sqlite3.connect(target.chat.db_path, timeout=0)) as probe:
            try:
                probe.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                assert error.sqlite_errorcode == sqlite3.SQLITE_BUSY
                return False
            return True

    create_session = ResearchSessionsDB.create_session
    create_job = target.manager.create_job

    def guarded_insert(db, **kwargs):
        assert not another_writer_can_enter(), "owner closure could overtake the Research receipt"
        result = create_session(db, **kwargs)
        assert not another_writer_can_enter(), "owner fence released before Research committed"
        return result

    def outside_fence(**kwargs):
        assert another_writer_can_enter(), "Jobs enqueue still holds the Chat owner fence"
        return create_job(**kwargs)

    monkeypatch.setattr(ResearchSessionsDB, "create_session", guarded_insert)
    monkeypatch.setattr(target.manager, "create_job", outside_fence)
    await _assert_linked_endpoint_persists_original(target, monkeypatch)


async def test_linked_intake_refuses_epoch_closed_after_capture(target, monkeypatch):
    accept = research_runs.accept_original_research_chat
    receipt = await persisted_receipt(target.setup, target.chat, "research-before-acceptance")

    async def close_before_persistence(owner, chat_id):
        accepted = await accept(owner, chat_id)
        qualify(target.chat, monkeypatch)
        complete(target.chat, bind(target.chat, receipt))
        return accepted

    monkeypatch.setattr(research_runs, "accept_original_research_chat", close_before_persistence)
    with pytest.raises(HTTPException) as refused:
        await research_runs.create_research_run(
            payload=ResearchRunCreateRequest.model_validate(
                {"query": "Late", "chat_handoff": {"chat_id": target.chat_id}}
            ),
            current_user=SimpleNamespace(id=target.user_id),
            service=target.service,
        )
    assert refused.value.status_code == 400
    assert target.db.list_sessions(str(target.user_id)) == []
    assert target.manager.list_jobs(domain="research", owner_user_id=str(target.user_id)) == []


async def test_linked_endpoint_refuses_missing_chat_without_run_or_job(target):
    with pytest.raises(HTTPException) as caught:
        await research_runs.create_research_run(
            payload=ResearchRunCreateRequest.model_validate(
                {
                    "query": "Missing origin",
                    "chat_handoff": {"chat_id": "missing-origin"},
                }
            ),
            current_user=SimpleNamespace(id=target.user_id),
            service=target.service,
        )
    assert caught.value.status_code == 400
    assert target.db.list_sessions(str(target.user_id)) == []
    assert target.manager.list_jobs(domain="research", owner_user_id=str(target.user_id)) == []


async def test_linked_intake_refuses_replacement_after_capture(target, monkeypatch):
    accept = research_runs.accept_original_research_chat

    async def replace_before_persistence(owner, chat_id):
        accepted = await accept(owner, chat_id)
        assert target.chat.hard_delete_conversation(chat_id)
        assert target.chat.add_conversation({"id": chat_id, "title": "Replacement"}) == chat_id
        return accepted

    monkeypatch.setattr(research_runs, "accept_original_research_chat", replace_before_persistence)
    with pytest.raises(HTTPException, match="research_chat_original_unavailable"):
        await research_runs.create_research_run(
            payload=ResearchRunCreateRequest.model_validate(
                {"query": "Bound to original", "chat_handoff": {"chat_id": target.chat_id}}
            ),
            current_user=SimpleNamespace(id=target.user_id),
            service=target.service,
        )
    assert target.db.list_sessions(str(target.user_id)) == []
    assert target.manager.list_jobs(domain="research", owner_user_id=str(target.user_id)) == []


def _subject_json(target):
    chat = target.chat.get_conversation_by_id(target.chat_id)
    target.chat.close_connection()
    return execution_json({**asdict(target.subject), "source_incarnation_id": chat["source_incarnation_id"]})


def _bound_packaging(target, *, legacy_subject=False):
    session = target.db.create_session(
        owner_user_id=str(target.user_id),
        query="Finish once",
        source_policy="local_only",
        autonomy_mode="autonomous",
        limits_json={},
        phase="packaging",
    )
    target.db.create_chat_handoff(
        session_id=session.id,
        owner_user_id=session.owner_user_id,
        chat_id=target.chat_id,
        chat_admission_json=encode_native_admission(target.token),
        chat_subject_json=execution_json(asdict(target.subject)) if legacy_subject else _subject_json(target),
    )
    pending = target.db.compare_and_set_phase(
        session,
        phase="packaging",
        status="queued",
        control_state="running",
        active_job_id=None,
        phase_dispatch_json=new_phase_dispatch("packaging"),
    )
    bound = dispatch_pending_phase(target.manager, target.db, pending)
    _seed_packaging_artifacts(
        store=ResearchArtifactStore(base_dir=target.path / "outputs", db=target.db),
        session=bound,
    )
    return bound


class _PackagingCrash(RuntimeError):
    backoff_seconds = 0


async def _run_worker(target, monkeypatch, watch):
    stop = asyncio.Event()
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: target.manager)

    async def observe():
        while not watch():
            await asyncio.sleep(0.01)
        stop.set()

    worker = asyncio.create_task(
        jobs_worker.run_research_jobs_worker(
            stop,
            research_db_path=target.path / "research.db",
            outputs_dir=target.path / "outputs",
        )
    )
    observer = asyncio.create_task(observe())
    try:
        # Configured PostgreSQL verifies two complete catalogs around notification setup.
        timeout = 60 if target.chat.backend_type.value == "postgresql" else 6
        await asyncio.wait_for(asyncio.gather(worker, observer), timeout=timeout)
    finally:
        stop.set()
        for task in (worker, observer):
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def _hold_first_failure(target, monkeypatch):
    manager = target.manager
    fail_job = manager.fail_job
    acquire = manager.acquire_next_job
    released = []

    def hold_retry(job_id, **kwargs):
        result = fail_job(job_id, **kwargs)
        released.append(manager.get_job(job_id))
        return result

    monkeypatch.setattr(manager, "fail_job", hold_retry)
    monkeypatch.setattr(manager, "acquire_next_job", lambda *a, **kw: None if released else acquire(*a, **kw))
    await _run_worker(target, monkeypatch, lambda: bool(released))
    assert released[0]["status"] == "queued"
    return released[0]


async def _assert_interrupted_packaging_recovery(target, monkeypatch, reopen_before_retry):
    bound = _bound_packaging(target)
    job_id = int(bound.active_job_id)
    compare = ResearchSessionsDB.compare_and_set_phase
    crashed = []

    def crash_after_terminal(db, expected, **kwargs):
        updated = compare(db, expected, **kwargs)
        if kwargs["phase"] == "completed" and updated is not None:
            crashed.append(True)
            raise _PackagingCrash("interrupted after terminal commit")
        return updated

    with monkeypatch.context() as interrupt:
        interrupt.setattr(ResearchSessionsDB, "compare_and_set_phase", crash_after_terminal)
        queued = await _hold_first_failure(target, interrupt)

    assert crashed == [True]
    assert queued["uuid"] == bound.phase_dispatch_json["job_uuid"]
    terminal = target.db.get_session(bound.id)
    assert (terminal.phase, terminal.status, terminal.active_job_id) == ("completed", "completed", None)
    assert terminal.phase_dispatch_json == bound.phase_dispatch_json
    assert target.db.get_chat_handoff(bound.id).handoff_status == "pending"
    before = target.db.list_run_events_after(owner_user_id=bound.owner_user_id, session_id=bound.id, after_id=0)
    if reopen_before_retry:
        receipt = await persisted_receipt(target.setup, target.chat, "research-recovery-epoch")
        qualify(target.chat, monkeypatch)
        verified = complete(target.chat, bind(target.chat, receipt))
        with target.chat.transaction() as conn:
            target.chat.native_erasure.acknowledge_request(
                receipt.execution_id,
                completion_id=verified.completion_id,
                conn=conn,
            )
            target.chat.native_erasure.reopen_verified(
                verified.closed_epoch, completion_id=verified.completion_id, conn=conn
            )
        assert target.chat.capture_chat_write_admission() != target.token
    await _run_worker(target, monkeypatch, lambda: target.manager.get_job(job_id)["status"] == "completed")
    handoff = target.db.get_chat_handoff(bound.id)
    messages = target.chat.get_messages_for_conversation(target.chat_id)
    if reopen_before_retry:
        assert messages == [] and handoff.handoff_status == "failed"
        with CollectionsDatabase.for_user(target.user_id) as notifications:
            assert notifications.list_user_notifications(limit=10, offset=0) == []
    else:
        (completion,) = messages
        assert handoff.delivered_chat_message_id == completion["id"]
    assert target.db.get_session(bound.id).phase_dispatch_json == {}
    assert target.db.list_run_events_after(owner_user_id=bound.owner_user_id, session_id=bound.id, after_id=0) == before


@pytest.mark.parametrize("reopen_before_retry", [False, True], ids=["same-epoch", "erased-and-reopened"])
async def test_real_worker_recovers_same_packaging_job_after_terminal_commit(target, monkeypatch, reopen_before_retry):
    await _assert_interrupted_packaging_recovery(target, monkeypatch, reopen_before_retry)


@pytest.mark.parametrize("channel", ["chat_inserted", "notification_only"])
async def test_real_packaging_job_retries_lost_ack_without_switching_channels(target, monkeypatch, channel):
    await _assert_lost_ack_keeps_channel(target, monkeypatch, channel)


async def _assert_lost_ack_keeps_channel(target, monkeypatch, channel):
    bound = _bound_packaging(target)
    job_id = int(bound.active_job_id)
    if channel == "notification_only":
        chat = target.chat.get_conversation_by_id(target.chat_id)
        target.chat.soft_delete_conversation(target.chat_id, expected_version=chat["version"])
        target.chat.close_connection()

    transition = ResearchSessionsDB.transition_terminal_chat_handoff
    attempts = []

    def fail_ack(db, session, handoff, *, status, **kwargs):
        if status == channel:
            attempts.append(True)
            raise _PackagingCrash("interrupted after delivery")
        return transition(db, session, handoff, status=status, **kwargs)

    with monkeypatch.context() as interrupt:
        interrupt.setattr(ResearchSessionsDB, "transition_terminal_chat_handoff", fail_ack)
        retry_job = await _hold_first_failure(target, interrupt)

    assert attempts == [True], retry_job.get("error_message")
    assert retry_job["uuid"] == bound.phase_dispatch_json["job_uuid"]
    pending = target.db.get_chat_handoff(bound.id)
    assert pending.handoff_status == ("pending_notification" if channel == "notification_only" else "pending")
    with CollectionsDatabase.for_user(target.user_id) as notifications:
        before_notices = notifications.list_user_notifications(limit=10, offset=0)
    if channel == "notification_only":
        (notice,) = before_notices
        deleted_chat = target.chat.get_conversation_by_id(target.chat_id, include_deleted=True)
        target.chat.restore_conversation(target.chat_id, expected_version=deleted_chat["version"])
        target.chat.close_connection()
    else:
        (message,) = target.chat.get_messages_for_conversation(target.chat_id)
        assert before_notices == []
    before_events = target.db.list_run_events_after(owner_user_id=bound.owner_user_id, session_id=bound.id, after_id=0)
    before_artifacts = target.db.list_artifacts(bound.id)

    await _run_worker(target, monkeypatch, lambda: target.manager.get_job(job_id)["status"] == "completed")

    finished = target.db.get_chat_handoff(bound.id)
    messages = target.chat.get_messages_for_conversation(target.chat_id)
    target.chat.close_connection()
    with CollectionsDatabase.for_user(target.user_id) as notifications:
        assert notifications.list_user_notifications(limit=10, offset=0) == before_notices
    assert finished.handoff_status == channel
    if channel == "notification_only":
        assert messages == [] and finished.delivered_notification_id == notice.id
    else:
        assert [row["id"] for row in messages] == [message["id"]]
        assert finished.delivered_chat_message_id == message["id"]
    assert target.db.get_session(bound.id).phase_dispatch_json == {}
    assert target.db.list_artifacts(bound.id) == before_artifacts
    assert (
        target.db.list_run_events_after(owner_user_id=bound.owner_user_id, session_id=bound.id, after_id=0)
        == before_events
    )


@pytest.mark.parametrize("target", ["postgres"], indirect=True)
async def test_configured_postgres_linked_intake_and_terminal_delivery(target, monkeypatch):
    with scoped_context(user_id=target.user_id, is_admin=False):
        assert target.chat.backend_type.value == "postgresql"
        with monkeypatch.context() as observe:
            adm = await _assert_linked_endpoint_persists_original(target, observe)
        job = target.manager.get_job(int(adm.active_job_id))
        target.manager.cancel_job(job["id"], expected_uuid=job["uuid"], reason="fixture_intake_covered")
        # Use a separate live origin because the presentation case above deletes its chat.
        target.chat_id = target.chat.add_conversation({"character_id": 1, "title": "Package origin"})
        target.chat.close_connection()
        await _assert_interrupted_packaging_recovery(target, monkeypatch, False)


async def test_notification_rechecks_owner_after_reserving_channel(target, monkeypatch):
    bound = _bound_packaging(target)
    chat = target.chat.get_conversation_by_id(target.chat_id)
    target.chat.soft_delete_conversation(target.chat_id, expected_version=chat["version"])
    open_notifications = CollectionsDatabase.for_user
    observed = []

    def close_before_notification(user_id):
        observed.append(target.db.get_chat_handoff(bound.id).handoff_status)
        with target.chat.transaction() as conn:
            target.chat.native_owners.close_admission(str(user_id), expected_epoch=target.token.epoch, conn=conn)
        return open_notifications(user_id)

    with monkeypatch.context() as change_owner:
        change_owner.setattr(CollectionsDatabase, "for_user", staticmethod(close_before_notification))
        await _run_worker(
            target, monkeypatch, lambda: target.manager.get_job(int(bound.active_job_id))["status"] == "completed"
        )
    assert observed == ["pending_notification"]
    assert target.db.get_chat_handoff(bound.id).handoff_status == "failed"
    with open_notifications(target.user_id) as notifications:
        assert notifications.list_user_notifications(limit=10, offset=0) == []


@pytest.mark.parametrize("target", ["sqlite", "postgres"], indirect=True)
async def test_delayed_research_completion_preserves_reused_chat_id(target, monkeypatch):
    original = target.chat.get_conversation_by_id(target.chat_id)
    bound = _bound_packaging(target)
    user = SimpleNamespace(id=target.user_id)
    linked = await character_chat_sessions.list_chat_linked_research_runs(
        chat_id=target.chat_id, db=target.chat, current_user=user, research_service=target.service,
    )
    assert [row.run_id for row in linked.runs] == [bound.id]
    assert target.chat.hard_delete_conversation(target.chat_id)
    assert target.chat.add_conversation({"id": target.chat_id, "title": "Different chat"}) == target.chat_id
    replacement = target.chat.get_conversation_by_id(target.chat_id)
    assert replacement["source_incarnation_id"] != original["source_incarnation_id"]
    target.chat.close_connection()

    await _run_worker(
        target, monkeypatch, lambda: target.manager.get_job(int(bound.active_job_id))["status"] == "completed"
    )

    assert target.chat.get_messages_for_conversation(target.chat_id) == []
    handoff = target.db.get_chat_handoff(bound.id)
    assert handoff.handoff_status == "notification_only"
    with CollectionsDatabase.for_user(target.user_id) as notifications:
        assert notifications.get_user_notification(handoff.delivered_notification_id).link_id == bound.id
    response = await research_runs.get_research_run(
        session_id=bound.id, current_user=user, service=target.service,
    )
    assert response.chat_id is None
    linked = await character_chat_sessions.list_chat_linked_research_runs(
        chat_id=target.chat_id, db=target.chat, current_user=user, research_service=target.service,
    )
    assert linked.runs == []


async def test_legacy_frozen_handoff_keeps_completed_report_without_linking_chat(target, monkeypatch):
    bound = _bound_packaging(target, legacy_subject=True)
    user = SimpleNamespace(id=target.user_id)
    await _run_worker(
        target, monkeypatch, lambda: target.manager.get_job(int(bound.active_job_id))["status"] == "completed"
    )

    response = await research_runs.get_research_run(session_id=bound.id, current_user=user, service=target.service)
    assert response.status == "completed"
    assert response.chat_id is None
    assert target.chat.get_messages_for_conversation(target.chat_id) == []
    with CollectionsDatabase.for_user(target.user_id) as notifications:
        assert notifications.list_user_notifications(limit=10, offset=0) == []
    linked = await character_chat_sessions.list_chat_linked_research_runs(
        chat_id=target.chat_id, db=target.chat, current_user=user, research_service=target.service,
    )
    assert linked.runs == []


@pytest.mark.parametrize("target", ["postgres"], indirect=True)
async def test_configured_postgres_one_slot_preserves_notification_after_lost_ack(target, monkeypatch):
    with scoped_context(user_id=target.user_id, is_admin=False):
        with CollectionsDatabase.for_user(target.user_id) as notifications:
            assert notifications.backend is target.chat.backend
        pool = target.chat.backend.get_pool()._pool
        pool.resize(1, 1)
        monkeypatch.setattr(pool, "timeout", 0.5)
        try:
            # resize() retains already-created idle connections until their normal retirement.
            with ExitStack() as surplus:
                while pool.get_stats()["pool_available"] > 1:
                    surplus.enter_context(pool.connection(timeout=1))
                assert pool.get_stats()["pool_available"] == 1
                await _assert_lost_ack_keeps_channel(target, monkeypatch, "notification_only")
        finally:
            pool.resize(1, target.chat.backend.config.pool_size)


async def test_terminal_retry_rejects_other_numeric_uuid_and_dispatch_authority(target, monkeypatch):
    bound = _bound_packaging(target)
    acquired = target.manager.acquire_next_job(domain="research", queue="default", lease_seconds=60, worker_id="test")

    def require_lease():
        assert target.manager.has_live_processing_lease(acquired["id"], owner_user_id=bound.owner_user_id)

    target.db.bind_phase_writer(bound, require_lease)
    terminal = target.db.compare_and_set_phase(
        bound,
        phase="completed",
        status="completed",
        control_state="running",
        active_job_id=None,
        phase_dispatch_json={},
    )

    async def unexpected_delivery(**_kwargs):
        pytest.fail("unrelated authority must not reach delivery")

    monkeypatch.setattr(jobs_worker, "deliver_research_chat_handoff", unexpected_delivery)
    for changed in (
        {"id": acquired["id"] + 1},
        {"uuid": "another-job"},
        {"owner_user_id": str(target.user_id + 1)},
        {"queue": "other"},
        {"job_type": "other"},
        {"payload": {**acquired["payload"], "session_id": "another-run"}},
        {"payload": {**acquired["payload"], "dispatch_id": "another-dispatch"}},
        {"payload": {**acquired["payload"], "policy_version": 12}},
    ):
        assert await jobs_worker._finish_terminal_chat_handoff(
            target.db,
            terminal,
            {**acquired, **changed},
            target.path / "outputs",
            require_lease,
        ) == {"obsolete": True}
    assert target.db.get_chat_handoff(bound.id).handoff_status == "pending"
    assert target.db.get_session(bound.id).phase_dispatch_json == bound.phase_dispatch_json


async def test_terminal_acknowledgement_recognizes_its_exact_committed_effect(target, monkeypatch):
    bound = _bound_packaging(target)
    job_id = int(bound.active_job_id)
    transition = ResearchSessionsDB.transition_terminal_chat_handoff
    attempts = []

    def lost_response(db, session, handoff, *, status, **kwargs):
        response = transition(db, session, handoff, status=status, **kwargs)
        if status == "chat_inserted":
            attempts.append(response.delivered_chat_message_id)
            raise sqlite3.OperationalError("interrupted after acknowledgement commit")
        return response

    monkeypatch.setattr(ResearchSessionsDB, "transition_terminal_chat_handoff", lost_response)
    await _run_worker(target, monkeypatch, lambda: target.manager.get_job(job_id)["status"] == "completed")
    (message,) = target.chat.get_messages_for_conversation(target.chat_id)
    assert attempts == [message["id"]]
    assert target.db.get_chat_handoff(bound.id).delivered_chat_message_id == message["id"]
    assert target.db.get_session(bound.id).phase_dispatch_json == {}
