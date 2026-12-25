"""Independent evaluation workers must honor the first committed terminal outcome."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import UnifiedEvaluationService
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent


@pytest.mark.integration
@pytest.mark.parametrize("backend_name", ["sqlite", "postgres"])
def test_first_terminal_writer_preserves_receipt(tmp_path, request, backend_name):
    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    path = str(tmp_path / "runs.db")
    worker = EvaluationsDatabase(path, backend=backend)
    other = EvaluationsDatabase(path, backend=backend)
    evaluation = worker.create_evaluation("lifecycle", "exact_match", {}, created_by="owner")

    for initial, terminal in [
        ("pending", "cancelled"),
        ("running", "cancelled"),
        ("pending", "completed"),
        ("running", "completed"),
        ("running", "failed"),
    ]:
        run = worker.create_run(evaluation)
        if initial == "running":
            assert worker.update_run_status(run, "running")
            assert worker.update_run_progress(run, {"completed_samples": 1}, results={"partial": True})
        if terminal == "completed":
            assert other.store_run_results(run, {"score": 1}, {"tokens": 2})
        else:
            assert other.update_run_status(run, terminal, error_message="original")
        receipt = other.get_run(run)
        assert receipt["status"] == terminal
        assert worker.update_run_status(run, "running") is False
        assert worker.update_run_status(run, "cancelled") is False
        assert worker.update_run_status(run, "failed", error_message="late failure") is False
        assert worker.update_run_progress(run, {"completed_samples": 99}) is False
        assert worker.update_run_progress(run, {}, results={"late": True}) is False
        assert worker.store_run_results(run, {"late": True}, {"tokens": 99}) is False
        assert worker.get_run(run) == receipt


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["start", "progress", "completion", "rag_completion", "failure"])
async def test_background_worker_respects_independent_cancellation(tmp_path, monkeypatch, boundary):
    path = str(tmp_path / "worker.db")
    service = UnifiedEvaluationService(path, enable_webhooks=False)
    runner = service.runner
    peer = EvaluationsDatabase(path)
    evaluation = peer.create_evaluation(
        "race",
        "model_graded" if boundary == "rag_completion" else "exact_match",
        {"sub_type": "rag_pipeline", "rag_pipeline": {"custom_metrics": False}} if boundary == "rag_completion" else {},
        created_by="owner",
    )
    run = peer.create_run(evaluation)
    eval_config = {"webhook_url": "https://example.test/hook"}
    if boundary == "start":
        assert peer.update_run_status(run, "cancelled")
    elif boundary == "failure":
        original = runner.db.update_run_status

        def cancel_before_failure(*args, **kwargs):
            status = kwargs.get("status") if "status" in kwargs else (args[1] if len(args) > 1 else None)
            if status == "failed":
                assert peer.update_run_status(run, "cancelled")
            return original(*args, **kwargs)

        monkeypatch.setattr(runner.db, "update_run_status", cancel_before_failure)
    else:
        eval_config["dataset_override"] = {"samples": []}
        method = "update_run_progress" if boundary == "progress" else "store_run_results"
        original = getattr(runner.db, method)

        def cancel_before_write(*args, **kwargs):
            assert peer.update_run_status(run, "cancelled")
            return original(*args, **kwargs)

        monkeypatch.setattr(runner.db, method, cancel_before_write)

    direct_delivery: list[tuple[object, ...]] = []
    webhook_events: list[WebhookEvent] = []

    async def record_direct_webhook(*args, **kwargs):
        direct_delivery.append((args, kwargs))

    async def record_service_webhook(**kwargs):
        webhook_events.append(kwargs["event"])

    monkeypatch.setattr(runner, "_send_webhook", record_direct_webhook)
    service.enable_webhooks = True
    service.webhook_manager = SimpleNamespace(send_webhook=record_service_webhook)

    try:
        await service._run_evaluation_async(run, evaluation, eval_config, "owner")
    except asyncio.CancelledError:
        pass

    saved = peer.get_run(run)
    assert saved["status"] == "cancelled"
    assert saved["results"] is None
    assert saved["error_message"] is None
    if boundary == "start":
        assert saved["started_at"] is None
        assert saved["progress"] is None
    if boundary == "progress":
        assert saved["progress"] is None
    assert direct_delivery == []
    assert all(event == WebhookEvent.EVALUATION_CANCELLED for event in webhook_events)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("exception", [ValueError, asyncio.CancelledError])
async def test_terminal_winner_between_service_read_and_update(tmp_path, monkeypatch, exception):
    path = str(tmp_path / "service.db")
    service = UnifiedEvaluationService(path, enable_webhooks=False)
    peer = EvaluationsDatabase(path)
    evaluation = peer.create_evaluation("race", "exact_match", {}, created_by="owner")
    run = peer.create_run(evaluation)
    assert peer.update_run_status(run, "running")
    service.enable_webhooks = True
    service.webhook_manager = SimpleNamespace(send_webhook=AsyncMock())
    service.circuit_breaker.call = AsyncMock(side_effect=exception("interrupted"))
    update = service.db.update_run_status

    def finish_before_transition(*args, **kwargs):
        assert peer.store_run_results(run, {"score": 1})
        return update(*args, **kwargs)

    monkeypatch.setattr(service.db, "update_run_status", finish_before_transition)
    try:
        await service._run_evaluation_async(run, evaluation, {"webhook_url": "https://example.test/hook"}, "owner")
    except asyncio.CancelledError:
        pass
    assert peer.get_run(run)["status"] == "completed"
    service.webhook_manager.send_webhook.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("win", ["completed", "cancelled"])
@pytest.mark.parametrize("registered", [False, True])
async def test_cancel_api_acknowledges_durable_winner(tmp_path, monkeypatch, win, registered):
    path = str(tmp_path / "api.db")
    service = UnifiedEvaluationService(path, enable_webhooks=False)
    peer = EvaluationsDatabase(path)
    evaluation = peer.create_evaluation("race", "exact_match", {}, created_by="owner")
    run = peer.create_run(evaluation)
    audit = AsyncMock()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.log_run_cancelled_async",
        audit,
    )
    database = service.runner.db if registered else service.db
    if registered:
        service.runner.running_tasks[run] = SimpleNamespace(cancel=lambda: None)
    update = database.update_run_status

    def win_before_cancel(*args, **kwargs):
        if win == "completed":
            assert peer.store_run_results(run, {"score": 1})
        else:
            assert peer.update_run_status(run, "cancelled")
        return update(*args, **kwargs)

    monkeypatch.setattr(database, "update_run_status", win_before_cancel)
    assert await service.cancel_run(run, created_by="other") is False
    assert await service.cancel_run(run, created_by="owner") is (win == "cancelled")
    receipt = peer.get_run(run)
    assert await service.cancel_run(run, created_by="owner") is (win == "cancelled")
    assert peer.get_run(run) == receipt
    audit.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_synchronous_outcome_controls_unified_projection(tmp_path, monkeypatch, cancel):
    path = str(tmp_path / "sync.db")
    service = UnifiedEvaluationService(path, enable_webhooks=False)
    peer = EvaluationsDatabase(path)
    runs = []
    create_run = service.db.create_run

    def register(*args, **kwargs):
        run = create_run(*args, **kwargs)
        runs.append(run)
        if cancel:
            assert peer.update_run_status(run, "cancelled")
        return run

    monkeypatch.setattr(service.db, "create_run", register)
    pending = service._store_evaluation_result("geval", {}, {"score": 1}, {"user_id": "owner"})
    if cancel:
        with pytest.raises(RuntimeError, match="retired"):
            await pending
    else:
        await pending
    run = peer.get_run(runs[0], created_by="owner")
    assert run["status"] == ("cancelled" if cancel else "completed")
    row = peer.get_unified_evaluation(run["eval_id"])
    if cancel:
        assert row is None or row.get("status") != "completed"
    else:
        assert row["status"] == "completed"
        assert run["results"] == {"score": 1}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("provider_failure", [False, True])
async def test_rag_grid_stops_at_first_retired_sample(tmp_path, monkeypatch, provider_failure):
    path = str(tmp_path / "rag.db")
    service = UnifiedEvaluationService(path, enable_webhooks=False)
    peer = EvaluationsDatabase(path)
    spec = {"sub_type": "rag_pipeline", "rag_pipeline": {"custom_metrics": False}}
    evaluation = peer.create_evaluation("rag", "model_graded", spec, created_by="owner")
    run = peer.create_run(evaluation)
    assert peer.update_run_status(run, "running")
    calls = []

    async def retrieve(config):
        calls.append(config.request.query)
        assert peer.update_run_status(run, "cancelled")
        if provider_failure:
            raise ValueError("retrieval unavailable")
        return {"documents": [], "generated_answer": "", "timings": {}}

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.eval_runner.run_rag_pipeline", retrieve)
    service.runner._rag_evaluator = SimpleNamespace(evaluate=AsyncMock(return_value={}))
    samples = [{"input": {"question": query}, "expected": {"answer": ""}} for query in ["one", "two"]]
    with pytest.raises(asyncio.CancelledError):
        await service.runner._execute_rag_pipeline_run(run, samples, spec, {}, "owner")
    assert calls == ["one"]
    assert peer.get_run(run)["progress"]["completed_samples"] == 0
