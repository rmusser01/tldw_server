"""Durability boundaries of core evaluation dispatch, including actual reopens."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent

pytestmark = pytest.mark.asyncio
SAMPLES = [{"input": {"output": value}, "expected": value} for value in ["one", "two", "three"]]


@pytest.fixture
def reopen(tmp_path, monkeypatch):
    monkeypatch.delenv("EVALUATIONS_TEST_DB_PATH", raising=False)
    monkeypatch.setattr(services, "log_run_started_async", AsyncMock())
    hooks = AsyncMock()

    def create():
        service = services.UnifiedEvaluationService(str(tmp_path / "evaluations.db"), enable_webhooks=False)
        service.enable_webhooks = True
        service.webhook_manager = hooks
        return service

    return create


async def accept(service):
    evaluation = service.db.create_evaluation("test", "exact_match", {"metrics": ["exact_match"]}, created_by="17")
    return await service.create_run(
        evaluation,
        "target",
        config={"batch_size": 1},
        dataset_override={"samples": SAMPLES},
        created_by="17",
        webhook_url="https://example.org/test",
        webhook_user_id="17",
    )


async def test_crash_after_commit_leaves_recoverable_work(reopen, monkeypatch):
    first = reopen()
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await accept(first)
    restarted = reopen()
    direct = AsyncMock()
    monkeypatch.setattr(restarted.runner, "_send_webhook", direct)
    assert await restarted.recover_pending_runs() == 1
    assert await reopen().recover_pending_runs() == 0
    result = restarted.db.get_run(run["id"], created_by="17")
    assert result["status"] == "completed"
    assert result["target_model"] == "target"
    assert result["config"] == {"batch_size": 1}
    assert [r["input"] for r in result["results"]["sample_results"]] == [s["input"] for s in SAMPLES]
    assert restarted.db.get_run(run["id"], created_by="18") is None
    assert services.log_run_started_async.await_count == 1
    assert [call.kwargs["event"] for call in restarted.webhook_manager.send_webhook.await_args_list] == [
        WebhookEvent.EVALUATION_STARTED,
        WebhookEvent.EVALUATION_COMPLETED,
    ]
    direct.assert_awaited_once()


async def test_interrupted_runner_resumes_only_unfinished_samples(reopen, monkeypatch):
    first = reopen()
    restarted = reopen()
    seen = []
    second_started = asyncio.Event()
    original = first.runner._eval_exact_match

    async def evaluate(**kwargs):
        value = kwargs["sample"]["expected"]
        if value == "two" and not second_started.is_set():
            second_started.set()
            await asyncio.Future()
        seen.append(value)
        return await original(**kwargs)

    for service in (first, restarted):
        monkeypatch.setattr(service.runner, "_eval_exact_match", evaluate)
        monkeypatch.setattr(service.runner, "_send_webhook", AsyncMock())
    run = await accept(first)
    await asyncio.wait_for(second_started.wait(), 4)
    await first.runner.shutdown()
    assert first.db.get_run(run["id"])["status"] == "running"
    assert await restarted.recover_pending_runs() == 1
    assert seen == ["one", "two", "three"]
    assert restarted.db.get_run(run["id"])["progress"]["completed_samples"] == 3
    assert restarted.webhook_manager.send_webhook.await_count == 2


@pytest.fixture(params=["sqlite", "postgres"])
def restart_pair(reopen, request, tmp_path):
    """Open two services against the same persisted execution history."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

    first, successor = reopen(), reopen()
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        request.addfinalizer(backend.get_pool().close_all)
        for service in (first, successor):
            service.db = service.runner.db = EvaluationsDatabase(str(tmp_path / "pg"), backend=backend)
    return first, successor


async def test_expired_delivery_keeps_the_unmarked_subscriber_event(restart_pair, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import evaluation_dispatch as dispatch

    first, successor = restart_pair
    now = 1000.0
    monkeypatch.setattr(dispatch, "time", SimpleNamespace(time=lambda: now))
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await accept(first)

    async def finish_after_expiry(*args, **kwargs):
        nonlocal now
        now += dispatch.LEASE_SECONDS + 1

    direct = AsyncMock(side_effect=finish_after_expiry)
    for service in restart_pair:
        monkeypatch.setattr(service.runner, "_send_webhook", direct)
    assert await first.recover_pending_runs() == 1
    assert first.db.get_run(run["id"])["status"] == "completed"
    execute = AsyncMock()
    monkeypatch.setattr(successor, "_run_evaluation_async", execute)
    assert await successor.recover_pending_runs() == 1
    assert await successor.recover_pending_runs() == 0
    execute.assert_not_awaited()
    direct.assert_awaited_once()
    calls = successor.webhook_manager.send_webhook.await_args_list
    assert [call.kwargs["event"] for call in calls] == [
        WebhookEvent.EVALUATION_STARTED,
        WebhookEvent.EVALUATION_COMPLETED,
    ]
    assert calls[-1].kwargs["evaluation_id"] == run["id"]


async def test_interrupted_page_yields_to_older_waiting_work(restart_pair, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import evaluation_dispatch as dispatch

    first, successor = restart_pair
    now = 1000.0
    monkeypatch.setattr(dispatch, "time", SimpleNamespace(time=lambda: now))
    evaluation = first.db.create_evaluation("page", "exact_match", {}, created_by="17")
    queue = dispatch.RunDispatch(first.db)
    runs = [first.db.create_run(evaluation, "target", run_id=f"run_{i:02}", dispatch=("17", {})) for i in range(33)]
    page = queue.due()
    assert page == runs[:32]
    now += 1
    for run_id in page:
        claim = queue.claim(run_id)
        queue.release(run_id, claim["token"], finished=False)
    now += 1
    first.db.create_run(evaluation, "target", run_id="run_00_new", dispatch=("17", {}))
    assert dispatch.RunDispatch(successor.db).due() == [runs[-1], *page[:-1]]


async def test_restart_after_claim_fences_stale_writer(restart_pair, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import evaluation_dispatch as dispatch

    first, successor = restart_pair
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await accept(first)
    run_id = run["id"]
    queue = dispatch.RunDispatch(first.db)
    claim = queue.claim(run_id)
    assert claim["owner"] == "17"
    assert await successor.recover_pending_runs() == 0
    assert first.db.update_run_status(run_id, "running")
    with queue.transaction() as conn:
        conn.execute("UPDATE evaluation_run_dispatch SET available_at = 0 WHERE run_id = ?", (run_id,))
    second = dispatch.RunDispatch(successor.db)
    fresh = second.claim(run_id)
    assert fresh["token"] != claim["token"]
    context = dispatch.active_claim.set((run_id, claim["token"]))
    try:
        assert not first.db.store_run_results(run_id, {"stale": True})
        assert not first.db.update_run_status(run_id, "failed")
        assert not first.db.update_run_progress(run_id, {"stale": True})
    finally:
        dispatch.active_claim.reset(context)
    second.release(run_id, fresh["token"], finished=False)
    monkeypatch.setattr(successor.runner, "_send_webhook", AsyncMock())
    assert await successor.recover_pending_runs() == 1
    assert first.db.get_run(run_id)["status"] == "completed"
    assert queue.due() == []


async def test_real_worker_finds_committed_sqlite_store_without_user_request(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Evaluations.run_recovery import run_recovery_worker

    monkeypatch.delenv("EVALUATIONS_TEST_DB_PATH", raising=False)
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", staticmethod(lambda **kwargs: tmp_path))
    monkeypatch.setattr(services, "log_run_started_async", AsyncMock())
    (tmp_path / "17" / DatabasePaths.EVALUATIONS_SUBDIR).mkdir(parents=True)
    service = services.UnifiedEvaluationService(str(DatabasePaths.resolve_evaluations_db_path("17")))
    evaluation = service.db.create_evaluation("resume", "exact_match", {}, created_by="17")
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await service.create_run(evaluation, "test", dataset_override={"samples": SAMPLES}, created_by="17")
    from tldw_Server_API.app.core.Evaluations import run_recovery

    files = list(run_recovery.pending_sqlite_files())
    assert len(files) == 1
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"invalid")
    monkeypatch.setattr(run_recovery, "pending_sqlite_files", lambda: iter([broken, *files]))
    shutdown = services.UnifiedEvaluationService.shutdown
    closed = []

    async def close(instance):
        await shutdown(instance)
        closed.append(instance)

    monkeypatch.setattr(services.UnifiedEvaluationService, "shutdown", close)
    stop = asyncio.Event()
    worker = asyncio.create_task(run_recovery_worker(stop))
    try:
        async with asyncio.timeout(6):
            while service.db.get_run(run["id"])["status"] != "completed":
                await asyncio.sleep(0.02)
    finally:
        stop.set()
        await worker
    assert len(closed) == 1
    assert not closed[0]._initialized


async def test_recovery_never_substitutes_server_key_for_unavailable_owner_key(reopen, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.evaluation_dispatch import RunDispatch
    from tldw_Server_API.app.core.Usage import own_key_credentials

    service = reopen()
    evaluation = service.db.create_evaluation("test", "model_graded", {"provider": "openai"}, created_by="17")
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await service.create_run(
            evaluation,
            "model",
            config={"model": "other"},
            dataset_override={"samples": SAMPLES},
            created_by="17",
            provider_credentials=object(),
        )
    queue = RunDispatch(service.db)
    assert queue.due() == []
    claimed = queue.claim(run["id"], initial=True)
    assert claimed["request"]["own_key"] is True
    queue.release(run["id"], claimed["token"], finished=False)
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(own_key_credentials, "users_own_key_credentials", lookup)
    restarted = reopen()
    never = AsyncMock()
    monkeypatch.setattr(restarted.runner, "run_evaluation", never)
    assert await restarted.recover_pending_runs() == 1
    assert restarted.db.get_run(run["id"])["status"] == "failed"
    assert lookup.await_args.args == ("17", "openai")
    never.assert_not_awaited()


async def test_scanner_allows_original_handoff_with_request_only_key(reopen):
    from tldw_Server_API.app.core.Evaluations.run_recovery import dispatch_run

    service = reopen()
    evaluation = service.db.create_evaluation("test", "exact_match", {}, created_by="17")
    config = {"api_key": "request-only"}
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await service.create_run(
            evaluation, "model", config=config, dataset_override={"samples": SAMPLES}, created_by="17"
        )
    assert "api_key" not in run["config"]
    assert await reopen().recover_pending_runs() == 0
    assert await dispatch_run(service, run["id"], request_config=config)
    assert service.db.get_run(run["id"])["status"] == "completed"


@pytest.mark.parametrize("event", [WebhookEvent.EVALUATION_COMPLETED, WebhookEvent.EVALUATION_CANCELLED])
async def test_terminal_delivery_survives_lease_renewal(reopen, monkeypatch, event):
    from tldw_Server_API.app.core.Evaluations import run_recovery

    service = reopen()
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await accept(service)
    if event == WebhookEvent.EVALUATION_CANCELLED:
        service.db.update_run_status(run["id"], "cancelled")
    monkeypatch.setattr(run_recovery, "LEASE_SECONDS", 0.03)
    monkeypatch.setattr(service.runner, "_send_webhook", AsyncMock())
    delivered = []
    heartbeat = asyncio.Event()
    loop = asyncio.get_running_loop()
    renew = run_recovery.RunDispatch.renew

    def observe_renewal(repo, run_id, token):
        renewed = renew(repo, run_id, token)
        loop.call_soon_threadsafe(heartbeat.set)
        return renewed

    async def deliver(**kwargs):
        if kwargs["event"] == event:
            for _ in range(2):
                heartbeat.clear()
                await heartbeat.wait()
            delivered.append(kwargs["evaluation_id"])

    monkeypatch.setattr(run_recovery.RunDispatch, "renew", observe_renewal)
    monkeypatch.setattr(service.webhook_manager, "send_webhook", deliver)
    async with asyncio.timeout(5):
        await service.recover_pending_runs()
    assert delivered == [run["id"]]  # nosec B101 - pytest verifies one terminal delivery.
    assert await reopen().recover_pending_runs() == 0  # nosec B101 - pytest verifies no duplicate delivery.


async def test_remote_cancel_still_interrupts_active_runner(reopen, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import run_recovery

    service = reopen()
    monkeypatch.setattr(run_recovery, "LEASE_SECONDS", 0.03)
    started = asyncio.Event()

    async def evaluate(**kwargs):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(service.runner, "_eval_exact_match", evaluate)
    run = await accept(service)
    task = service.runner.running_tasks[run["id"]]
    async with asyncio.timeout(5):
        await started.wait()
        assert reopen().db.update_run_status(run["id"], "cancelled")  # nosec B101 - pytest verifies remote cancellation persisted.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.shield(task)
    assert task.cancelled()  # nosec B101 - pytest verifies active execution interrupted.
    assert await reopen().recover_pending_runs() == 0  # nosec B101 - pytest verifies cancelled dispatch retired immediately.
    assert service.db.get_run(run["id"])["status"] == "cancelled"  # nosec B101 - pytest verifies terminal state preserved.


async def test_active_cancel_delivers_cancelled_webhook_and_retires_dispatch(reopen, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.evaluation_dispatch import RunDispatch

    service = reopen()
    started = asyncio.Event()
    delivered: list[tuple[WebhookEvent, str]] = []

    async def evaluate(**kwargs):
        started.set()
        await asyncio.Future()

    async def record_webhook(*, user_id, event, evaluation_id, data):
        delivered.append((event, evaluation_id))

    monkeypatch.setattr(service.runner, "_eval_exact_match", evaluate)
    monkeypatch.setattr(service.webhook_manager, "send_webhook", record_webhook)
    run = await accept(service)
    task = service.runner.running_tasks[run["id"]]
    async with asyncio.timeout(5):
        await started.wait()
        assert await service.cancel_run(run["id"], created_by="17") is True  # nosec B101 - pytest verifies cancel succeeded.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.shield(task)
    assert service.db.get_run(run["id"])["status"] == "cancelled"  # nosec B101 - pytest verifies cancelled status.
    assert (WebhookEvent.EVALUATION_CANCELLED, run["id"]) in delivered  # nosec B101 - pytest verifies immediate cancellation webhook.
    assert RunDispatch(service.db).due() == []  # nosec B101 - pytest verifies dispatch retired without background worker.


async def test_recover_pending_runs_stops_promptly_on_stop_event(reopen, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.evaluation_dispatch import RunDispatch
    from tldw_Server_API.app.core.Evaluations import run_recovery

    service = reopen()
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await accept(service)
    queue = RunDispatch(service.db)
    claimed = queue.claim(run["id"], initial=True)
    queue.release(run["id"], claimed["token"], finished=False)
    entered = asyncio.Event()
    child_cancelled = asyncio.Event()

    async def slow_evaluate(**kwargs):
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            child_cancelled.set()
            raise

    restarted = reopen()
    monkeypatch.setattr(restarted.runner, "_eval_exact_match", slow_evaluate)
    stop_event = asyncio.Event()
    recovery = asyncio.create_task(run_recovery.recover_pending_runs(restarted, stop_event))
    async with asyncio.timeout(5):
        await entered.wait()
        stop_event.set()
        count = await recovery
        await child_cancelled.wait()
    assert count == 0  # nosec B101 - pytest verifies interrupted run was not counted complete.
    assert restarted.db.get_run(run["id"])["status"] in {"pending", "running"}  # nosec B101 - pytest verifies run stays recoverable.


async def test_recovery_preserves_initial_started_at(reopen):
    service = reopen()
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await accept(service)
    assert service.db.update_run_status(run["id"], "running") is True  # nosec B101 - pytest verifies initial running transition.
    initial_started_at = service.db.get_run(run["id"])["started_at"]
    assert initial_started_at is not None  # nosec B101 - pytest verifies started_at recorded.
    assert service.db.update_run_status(run["id"], "running") is True  # nosec B101 - pytest verifies resumed running transition.
    assert service.db.get_run(run["id"])["started_at"] == initial_started_at  # nosec B101 - pytest verifies started_at preserved.


async def test_postgres_worker_ignores_cached_sqlite_service(reopen, monkeypatch, request, pg_database_config):
    from tldw_Server_API.app.core.DB_Management import content_backend
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults
    from tldw_Server_API.app.core.Evaluations import run_recovery

    sqlite_service = reopen()
    monkeypatch.setattr(services, "_service_instance", sqlite_service)
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        old_run = await accept(sqlite_service)
    monkeypatch.setattr(sqlite_service.runner, "_send_webhook", AsyncMock())
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    request.addfinalizer(backend.get_pool().close_all)
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: backend)
    monkeypatch.setattr(defaults, "ensure_content_backend_loaded", lambda: backend)
    postgres_service = reopen()
    assert postgres_service.db.backend is backend  # nosec B101 - pytest verifies the writer targets PostgreSQL.
    evaluation = postgres_service.db.create_evaluation("resume", "exact_match", {}, created_by="17")
    with patch.object(asyncio, "create_task", side_effect=lambda coro: coro.close()):
        run = await postgres_service.create_run(
            evaluation, "test", dataset_override={"samples": SAMPLES}, created_by="17"
        )
    stop = asyncio.Event()
    recover = run_recovery.recover_pending_runs

    async def one_scan(service, stop_event):
        try:
            return await recover(service, stop_event)
        finally:
            stop.set()

    monkeypatch.setattr(run_recovery, "recover_pending_runs", one_scan)
    async with asyncio.timeout(8):
        await run_recovery.run_recovery_worker(stop)
    assert sqlite_service.db.get_run(old_run["id"])["status"] == "pending"  # nosec B101 - pytest verifies inactive store untouched.
    assert postgres_service.db.get_run(run["id"])["status"] == "completed"  # nosec B101 - pytest verifies active store drained.
