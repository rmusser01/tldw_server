"""Frozen Radar evidence through the ordinary Watchlists artifact and delivery ledger."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.AuthNZ.email_service import EmailDeliveryUnconfirmed
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Notifications.service import NotificationsService
from tldw_Server_API.app.core.Watchlists import academic_delivery, briefing_delivery, briefing_fulfillment
from tldw_Server_API.app.core.Watchlists.academic_monitor import freeze_occurrence
from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import AudioBriefingTriggerResult
from tldw_Server_API.app.core.Watchlists.report_evidence import academic_report_evidence
from tldw_Server_API.tests.Watchlists.test_radar_runs import scenario as scenario
from tldw_Server_API.tests.Watchlists.test_radar_store import spec

pytestmark = pytest.mark.integration


@pytest.fixture()
def daily(monkeypatch, tmp_path):
    """Use real owner-scoped stores and fake only the frozen selection and remote systems."""
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda owner: tmp_path)
    db = WatchlistsDatabase(
        17,
        backend=DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "daily.db"))
        ),
    )
    outputs = CollectionsDatabase(17, backend=db.backend)
    store = RadarStore(db)
    body = spec(db.create_watchlist(name="Daily").id)
    body["delivery"] = {"max_items": 1, "email": True, "chatbook": True}
    row = store.create(body, "key")
    db.set_job_schedule_id(row["job_id"], "g1")
    row = store.activate(row["id"], 1, "g1", "2026-10-03T07:30:00+00:00")
    slot = freeze_occurrence(db.get_job(row["job_id"]), "2026-10-03", "scheduled")
    now = datetime(2026, 10, 3, 8, tzinfo=timezone.utc)
    run, _ = store.admit(row, slot, now)
    db.update_run(run, status="partial", finished_at=now.isoformat())
    frozen = {
        "id": "frozen",
        "job_id": row["job_id"],
        "run_id": run,
        "monitor_id": row["id"],
        "revision": 1,
        "watchlist_id": row["watchlist_id"],
        "occurrence": slot,
        "status": "partial",
        "providers": {"openalex": {"status": "complete"}, "arxiv": {"status": "rate_limited"}},
        "selected": [
            {
                "id": "match1",
                "work_id": "work1",
                "title": "Research record",
                "first_seen": now.isoformat(),
                "monitor_id": row["id"],
                "reason": "maize",
                "observation": {
                    "id": "observation1",
                    "provider": "openalex",
                    "url": "https://openalex.org/W1",
                    "published_at": "2026-10-01",
                },
                "card": {
                    "status": "ready",
                    "version": "card1",
                    "claims": [{"field": "method", "text": "A field trial", "evidence_version": "observation1"}],
                    "suggestions": ["Unverified suggestion"],
                },
            }
        ],
        "omitted_count": 2,
        "output_prefs": academic_delivery.output_preferences(body["delivery"]),
    }
    monkeypatch.setattr(academic_delivery, "read_snapshot", lambda db, key: frozen if key == "frozen" else None)
    for method in ("get_items_by_ids", "list_items"):
        monkeypatch.setattr(db, method, Mock(side_effect=AssertionError("scraped selection not allowed")))
    scheduler = SimpleNamespace(
        submit=AsyncMock(return_value="scheduled"),
        worker_pool=SimpleNamespace(get_status=lambda: {"workers_by_queue": {"watchlists": 1}}),
    )
    return db, outputs, frozen, scheduler


async def test_frozen_output_replay_and_evidence(daily, tmp_path):
    db, outputs, frozen, scheduler = daily
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    again = await academic_delivery.fulfill_radar_briefing(
        db, dict(frozen, run_id=9999), collections_db=outputs, scheduler=scheduler
    )
    assert first.occurrence_id == again.occurrence_id
    assert first.output_id is not None and first.output_id == again.output_id
    scheduler.submit.assert_awaited_once()
    output = outputs.get_output_artifact(first.output_id)
    metadata = json.loads(output.metadata_json)
    assert metadata["item_ids"] == []
    assert metadata["academic_briefing_id"] == frozen["id"]
    assert metadata["source_counts"]["succeeded"] == 1
    text = (tmp_path / output.storage_path).read_text()
    assert "Research record" in text and "A field trial" in text and "Unverified suggestion" not in text
    assert "arxiv" in text and "Updates" in text and "2 omitted" in text
    evidence = academic_report_evidence(frozen, first.output_id)
    assert evidence["immutable_snapshot"]
    assert evidence["snapshot"]["included_items"] == []
    assert evidence["snapshot"]["academic_briefing"]["selected"] == frozen["selected"]
    assert "output_prefs" not in evidence["snapshot"]["academic_briefing"]
    assert evidence["readiness"]["state"] == "warning"


async def test_ambiguous_smtp_receipt_requires_one_explicit_resend(daily, monkeypatch):
    db, outputs, frozen, scheduler = daily
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    user = AsyncMock(return_value={"id": 17, "email": "reader@example.com"})
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=SimpleNamespace(get_user_by_id=user)))
    smtp = AsyncMock(side_effect=[EmailDeliveryUnconfirmed(), EmailDeliveryUnconfirmed(), True])
    monkeypatch.setattr(NotificationsService, "_ensure_email_service", lambda self: SimpleNamespace(send_email=smtp))
    chatbook = Mock(return_value=SimpleNamespace(status="stored", details={"document_id": "doc"}))
    monkeypatch.setattr(NotificationsService, "deliver_chatbook", chatbook)

    async def deliver(**kwargs):
        return await briefing_delivery.deliver_briefing_occurrence(
            occurrence_id=first.occurrence_id, watchlists_db=db, collections_db=outputs, **kwargs
        )

    result = await deliver()
    assert result.adapters == {"email": "unknown", "chatbook": "successful"}
    assert smtp.await_args is not None
    assert smtp.await_args.kwargs["raise_on_uncertain_delivery"]
    assert smtp.await_args.kwargs["to_email"] == "reader@example.com"
    user.assert_awaited_with(17)
    assert (await deliver()).delivery_status == "unknown"
    assert (await deliver(requested_adapters={"email"})).delivery_status == "unknown"
    assert smtp.await_count == 1
    retry = {"requested_adapters": {"email"}, "confirmed_unknown_adapters": {"email"}}
    for status in ("unknown", "delivered"):
        await briefing_delivery.schedule_briefing_delivery(
            occurrence=db.get_briefing_occurrence(first.occurrence_id),
            audio_task_id=None,
            scheduler=scheduler,
            watchlists_db=db,
            **retry,
        )
        assert (await deliver(**retry)).delivery_status == status
        assert (await deliver(**retry)).delivery_status == status
    assert smtp.await_count == 3
    chatbook.assert_called_once()


@pytest.mark.parametrize("change", ["generation", "pause", "disabled"])
async def test_stale_delivery_cannot_send(daily, monkeypatch, change):
    db, outputs, frozen, scheduler = daily
    result = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    if change == "generation":
        db.set_job_schedule_id(frozen["job_id"], "g2")
    elif change == "disabled":
        monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "0")
    else:
        store = RadarStore(db)
        row = store.get(frozen["monitor_id"])
        store.change(row["id"], 1, row["spec"], "paused")
    notifications = AsyncMock()
    with pytest.raises(ValueError, match="stale_radar_briefing"):
        await briefing_delivery.deliver_briefing_occurrence(
            occurrence_id=result.occurrence_id, watchlists_db=db, collections_db=outputs, notifications=notifications
        )
    assert not notifications.mock_calls


async def test_audio_retry_uses_same_selection_and_request(daily, monkeypatch):
    db, outputs, frozen, scheduler = daily
    frozen["output_prefs"] = academic_delivery.output_preferences({"audio": True})
    trigger = AsyncMock(
        side_effect=[
            AudioBriefingTriggerResult(status="enqueue_failed"),
            AudioBriefingTriggerResult(status="submitted", task_id="audio", audio_request_id="wla_1"),
        ]
    )
    monkeypatch.setattr(briefing_fulfillment, "trigger_audio_briefing", trigger)
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    assert first.artifact_status == "failed"
    retry = await briefing_fulfillment.retry_briefing_stage(
        user_id=17,
        occurrence_id=first.occurrence_id,
        stage="compose_audio_script",
        watchlists_db=db,
        collections_db=outputs,
        scheduler=scheduler,
    )
    assert retry.audio_task_id == "audio" and retry.output_id == first.output_id
    initial, resumed = (call.kwargs for call in trigger.await_args_list)
    assert initial["audio_request_id"] == resumed["audio_request_id"]
    assert initial["items"] == resumed["items"]
    assert "A field trial" in resumed["items"][0]["summary"]


async def test_stale_queued_audio_and_delivery_skip_before_workflow(daily, monkeypatch):
    from tldw_Server_API.app.core.Scheduler.handlers import watchlists, workflows
    from tldw_Server_API.app.core.Watchlists import audio_briefing_workflow as audio

    db, outputs, frozen, scheduler = daily
    frozen["selected"] = []
    frozen["omitted_count"] = 0
    frozen["output_prefs"] = academic_delivery.output_preferences({"audio": True, "chatbook": True})
    monkeypatch.setattr(audio, "_resolve_workflow_tts_defaults", lambda _: ("local", "voice", "test"))
    monkeypatch.setattr(audio, "_ensure_workflows_queue_has_worker", AsyncMock(return_value=1))
    monkeypatch.setattr(WatchlistsDatabase, "for_user", lambda owner: db)
    monkeypatch.setattr(CollectionsDatabase, "for_user", lambda owner: outputs)
    monkeypatch.setattr(workflows, "_get_wf_db", Mock())
    monkeypatch.setattr(workflows.blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    audio_task, delivery_task = (call.kwargs["payload"] for call in scheduler.submit.await_args_list)
    assert audio_task["metadata"]["academic_briefing_id"] == frozen["id"]
    assert audio_task["inputs"]["items"][0]["status_kind"] == "no_material_updates"
    db.set_job_schedule_id(frozen["job_id"], "g2")
    for handler, payload in (
        (workflows.workflow_run, audio_task),
        (watchlists.watchlists_deliver_briefing, delivery_task),
    ):
        assert await handler(payload) == {"status": "skipped", "reason": "stale_radar_briefing"}
    occurrence = db.get_briefing_occurrence(first.occurrence_id)
    assert occurrence.artifact_status == "failed" and occurrence.delivery_status == "failed"


async def test_radar_only_scheduler_starts_a_delivery_consumer(daily, monkeypatch, tmp_path):
    """The dedicated collection worker cannot drain the general delivery queue."""
    from tldw_Server_API.app.core import Scheduler as SchedulerModule
    from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
    from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler
    from tldw_Server_API.app.services.workflows_scheduler import ensure_schedule_queue_worker

    db, outputs, frozen, _ = daily
    frozen["output_prefs"] = academic_delivery.output_preferences({"chatbook": True})
    scheduler = Scheduler(SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'tasks.db'}", base_path=tmp_path))
    monkeypatch.setattr(SchedulerModule, "get_global_scheduler", AsyncMock(return_value=scheduler))
    await scheduler.start()
    try:
        await ensure_schedule_queue_worker(scheduler, "watchlists_radar_v1")
        await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs)
        workers = scheduler.worker_pool.get_status()["workers_by_queue"]
        assert workers.get("watchlists", 0) >= 1
        assert workers["watchlists_radar_v1"] >= 1
    finally:
        await scheduler.stop()


async def test_health_restores_waiting_delivery_after_scheduler_restart(daily, monkeypatch, tmp_path):
    """Persist a delivery without consumers and restart without a new cron firing."""
    import asyncio

    from tldw_Server_API.app.core.Scheduler import scheduler as runtime
    from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
    from tldw_Server_API.app.services import research_radar_health as health

    db, outputs, frozen, _ = daily
    frozen["output_prefs"] = academic_delivery.output_preferences({"chatbook": True})
    config = SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'tasks.db'}", base_path=tmp_path)
    producer = runtime.Scheduler(config)
    await producer.start(start_workers=False)
    try:
        await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=producer)
    finally:
        await producer.stop()

    restarted = runtime.Scheduler(config)
    monkeypatch.setattr(runtime, "_GLOBAL_SCHEDULER", restarted)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "empty"))
    stop = asyncio.Event()

    async def owners():
        yield 17, None, ()
        stop.set()

    monkeypatch.setattr(health, "_owners", owners)
    monkeypatch.setattr(health, "radar_activity", lambda *_: (True, False))
    await restarted.start()
    try:
        assert (await restarted.get_queue_status("watchlists"))["size"] == 1
        await asyncio.wait_for(health.run_health_worker(stop), timeout=5)
        workers = restarted.worker_pool.get_status()["workers_by_queue"]
        assert workers.get("watchlists", 0) >= 1
        assert not workers.get("watchlists_radar_v1")
    finally:
        await restarted.stop()


async def test_failed_queue_admission_replays_before_any_external_attempt(daily):
    db, outputs, frozen, scheduler = daily
    frozen["output_prefs"] = academic_delivery.output_preferences({"chatbook": True})
    scheduler.submit.side_effect = [RuntimeError("offline"), "second"]
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    assert first.delivery_status == "failed"
    second = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    assert second.output_id == first.output_id
    notifications = AsyncMock()
    notifications.deliver_chatbook.return_value = SimpleNamespace(status="stored", details={"document_id": "doc"})
    sent = await briefing_delivery.deliver_briefing_occurrence(
        occurrence_id=first.occurrence_id,
        watchlists_db=db,
        collections_db=outputs,
        notifications=notifications,
    )
    assert sent.delivery_status == "delivered"
    notifications.deliver_chatbook.assert_awaited_once()


async def test_retry_endpoint_resolves_owned_receipt_and_stale_schedule(daily, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.core import Scheduler
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    db, outputs, frozen, scheduler = daily
    frozen["output_prefs"] = academic_delivery.output_preferences({"email": True})
    monkeypatch.setattr(Scheduler, "get_global_scheduler", AsyncMock(return_value=scheduler))
    account = AsyncMock(return_value={"id": 17, "email": "owner@example.com"})
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=SimpleNamespace(get_user_by_id=account)))
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    notifications = AsyncMock()
    notifications.deliver_email.side_effect = TimeoutError
    await briefing_delivery.deliver_briefing_occurrence(
        occurrence_id=first.occurrence_id,
        watchlists_db=db,
        collections_db=outputs,
        notifications=notifications,
    )
    app = FastAPI()
    app.include_router(watchlists.router)
    app.dependency_overrides[watchlists.get_request_user] = lambda: User(id=17, username="researcher", is_active=True)
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: db
    app.dependency_overrides[watchlists.get_collections_db_for_user] = lambda: outputs
    payload: dict[str, str | bool] = {"stage": "deliver:email"}
    url = f"/watchlists/runs/{frozen['run_id']}/briefing/retry"
    with TestClient(app) as client:
        assert client.post(url, json=payload).status_code == 409
        payload["confirm_unknown_delivery_retry"] = True
        response = client.post(url, json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["delivery"]["email"]["recipient_count"] == 1
        assert "owner@example.com" not in response.text
        assert scheduler.submit.await_args.kwargs["payload"]["confirmed_unknown_adapters"] == ["email"]
        db.set_job_schedule_id(frozen["job_id"], "g2")
        assert client.post(url, json=payload).status_code == 409


async def test_scheduled_collection_replays_one_report_with_retained_evidence(scenario, monkeypatch, tmp_path):
    """Exercise the actual collection, durable handoff, occurrence and Collections artifact."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import WatchlistReportEvidenceSnapshot
    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    db, _, monitor, sample = scenario
    outputs = CollectionsDatabase(17, backend=db.backend)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda owner: tmp_path)
    monkeypatch.setattr(CollectionsDatabase, "for_user", lambda owner: outputs)
    await academic_monitor.check_now(db, monitor["job_id"], "baseline")
    sample[:] = [4, 5]
    slot = freeze_occurrence(db.get_job(monitor["job_id"]), "2026-10-03", "scheduled")
    result = await academic_monitor.execute(db, monitor["job_id"], slot)
    frozen = BriefingStore(db).for_run(result["run_id"])
    receipt = db.get_briefing_occurrence_for_run(result["run_id"])
    assert receipt.delivery_status == "not_configured"
    assert receipt.artifact_status == "ready" and receipt.selected_count == 2
    assert json.loads(receipt.contract_json)["academic"]["occurrence"] == slot
    sample[:] = [6]
    replay = await academic_monitor.execute(db, monitor["job_id"], slot)
    assert replay["run_id"] == result["run_id"]
    assert (await academic_delivery.fulfill_radar_briefing(db, frozen)).output_id == receipt.output_id
    output = outputs.get_output_artifact(receipt.output_id)
    contents = (tmp_path / output.storage_path).read_text()
    assert "Record 4" in contents and "Record 5" in contents and "Record 6" not in contents
    monkeypatch.setattr(WatchlistsDatabase, "for_user", lambda owner: db)
    metadata = json.loads(output.metadata_json)
    evidence = await watchlists._load_output_report_evidence_payload(
        user_id=17, output_id=receipt.output_id, metadata=metadata
    )
    report = WatchlistReportEvidenceSnapshot.model_validate(evidence["snapshot"])
    assert report.academic_briefing is not None
    assert report.academic_briefing.id == frozen["id"]
    assert report.output_id == receipt.output_id and report.run_id == result["run_id"]
    assert [item.observation["id"] for item in report.academic_briefing.selected] == [
        paper["observation"]["id"] for paper in frozen["selected"]
    ]
    with pytest.raises(HTTPException) as error:
        await watchlists._load_output_report_evidence_payload(
            user_id=17, output_id=receipt.output_id, metadata={**metadata, "run_id": result["run_id"] + 1}
        )
    assert error.value.status_code == 404


async def _scheduled_briefing(scenario, monkeypatch, tmp_path, delivery):
    """Publish one real scheduled selection while the worker pool is full."""
    from tldw_Server_API.app.core import Scheduler
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    db, store, monitor, sample = scenario
    outputs = CollectionsDatabase(17, backend=db.backend)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda owner: tmp_path)
    monkeypatch.setattr(CollectionsDatabase, "for_user", lambda owner: outputs)
    core = SimpleNamespace(
        submit=AsyncMock(side_effect=lambda *args, queue_name, **kwargs: f"{queue_name}-task"),
        scale_workers=AsyncMock(return_value=0),
        worker_pool=SimpleNamespace(get_status=lambda: {"workers_by_queue": {}}),
    )
    monkeypatch.setattr(Scheduler, "get_global_scheduler", AsyncMock(return_value=core))
    job = monitor["job_id"]
    await academic_monitor.check_now(db, job, "baseline")
    store.change(monitor["id"], 1, monitor["spec"] | {"delivery": {"max_items": 1, **delivery}}, "pending")
    db.set_job_schedule_id(job, "g2")
    store.activate(monitor["id"], 2, "g2", monitor["next_run_at"])
    sample[:] = [4]
    run = await academic_monitor.execute(db, job, freeze_occurrence(db.get_job(job), "2026-10-03", "scheduled"))
    return core, run["run_id"]


async def _sweep_after_lease(db, monkeypatch):
    """Run two health sweeps once the handoff lease has expired."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor
    from tldw_Server_API.app.services import research_radar_health

    later = academic_monitor.now() + timedelta(minutes=11)
    monkeypatch.setattr(academic_monitor, "now", lambda: later)
    for _ in range(2):
        await research_radar_health.check_health(db)
    return later


async def test_refused_delivery_is_retried_by_a_later_health_sweep(scenario, monkeypatch, tmp_path):
    """A full worker pool must not retire a briefing whose delivery was never queued."""
    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore

    db = scenario[0]
    core, run = await _scheduled_briefing(scenario, monkeypatch, tmp_path, {"chatbook": True})
    refused = db.get_briefing_occurrence_for_run(run)
    assert refused.artifact_status == "ready" and refused.delivery_status == "failed"
    core.submit.assert_not_awaited()

    core.scale_workers.return_value = 1
    later = await _sweep_after_lease(db, monkeypatch)
    core.submit.assert_awaited_once()
    assert core.submit.await_args.args == ("watchlists_deliver_briefing",)
    queued = db.get_briefing_occurrence_for_run(run)
    assert queued.output_id == refused.output_id and queued.delivery_task_id == "watchlists-task"
    assert not BriefingStore(db).pending(later + timedelta(days=1))


async def test_refused_audio_is_retried_by_a_later_health_sweep(scenario, monkeypatch, tmp_path):
    """Audio that never reached the queue must not strand its briefing or the dependent delivery."""
    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
    from tldw_Server_API.app.core.Watchlists import audio_briefing_workflow

    monkeypatch.setattr(audio_briefing_workflow, "_resolve_workflow_tts_defaults", lambda _: ("local", "voice", "test"))
    db = scenario[0]
    core, run = await _scheduled_briefing(scenario, monkeypatch, tmp_path, {"audio": True, "chatbook": True})
    refused = db.get_briefing_occurrence_for_run(run)
    assert refused.output_id and refused.artifact_status == "failed"
    assert json.loads(refused.stages_json)["compose_audio_script"]["trigger_status"] == "queue_unavailable"
    core.submit.assert_not_awaited()

    core.scale_workers.return_value = 1
    later = await _sweep_after_lease(db, monkeypatch)
    audio, delivery = core.submit.await_args_list
    assert audio.args == ("workflow_run",) and delivery.args == ("watchlists_deliver_briefing",)
    assert delivery.kwargs["depends_on"] == ["workflows-task"]
    queued = db.get_briefing_occurrence_for_run(run)
    assert queued.output_id == refused.output_id and queued.audio_task_id == "workflows-task"
    assert not BriefingStore(db).pending(later + timedelta(days=1))


@pytest.mark.parametrize(
    "outcome",
    [
        AudioBriefingTriggerResult(status="enqueue_failed", reason="scheduler_submit_failed"),
        AudioBriefingTriggerResult(status="configuration_required", reason="tts_defaults_unavailable"),
        RuntimeError("provider"),
    ],
    ids=["uncertain-submission", "missing-voice", "provider-error"],
)
async def test_other_audio_failures_wait_for_an_explicit_retry(scenario, monkeypatch, tmp_path, outcome):
    """Only a refusal before submission proves that repeating the request cannot duplicate audio."""
    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore

    trigger = AsyncMock(side_effect=[outcome])
    monkeypatch.setattr(briefing_fulfillment, "trigger_audio_briefing", trigger)
    db = scenario[0]
    _, run = await _scheduled_briefing(scenario, monkeypatch, tmp_path, {"audio": True})
    later = await _sweep_after_lease(db, monkeypatch)
    trigger.assert_awaited_once()
    assert db.get_briefing_occurrence_for_run(run).artifact_status == "failed"
    assert not BriefingStore(db).pending(later + timedelta(days=1))


async def test_persist_retry_reads_frozen_versions_without_feed_lookups(daily, monkeypatch):
    db, outputs, frozen, scheduler = daily
    persist = briefing_fulfillment._persist_text_output
    monkeypatch.setattr(briefing_fulfillment, "_persist_text_output", AsyncMock(side_effect=OSError))
    result = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    assert result.artifact_status == "failed"
    monkeypatch.setattr(briefing_fulfillment, "_persist_text_output", persist)
    retry = await briefing_fulfillment.retry_briefing_stage(
        user_id=17,
        occurrence_id=result.occurrence_id,
        stage="persist_text",
        watchlists_db=db,
        collections_db=outputs,
        scheduler=scheduler,
    )
    assert retry.artifact_status == "ready"
    assert retry.stages["select"]["academic_briefing_id"] == frozen["id"]
    assert retry.stages["render_text"]["content_sha256"] == result.stages["render_text"]["content_sha256"]
    scheduler.submit.assert_awaited_once()


async def test_account_lookup_failure_keeps_chatbook_available(daily, monkeypatch):
    db, outputs, frozen, scheduler = daily
    result = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(side_effect=RuntimeError("unavailable")))
    chatbook = Mock(return_value=SimpleNamespace(status="stored", details={"document_id": "doc"}))
    monkeypatch.setattr(NotificationsService, "deliver_chatbook", chatbook)
    smtp = Mock()
    monkeypatch.setattr(NotificationsService, "_ensure_email_service", smtp)
    delivery = await briefing_delivery.deliver_briefing_occurrence(
        occurrence_id=result.occurrence_id,
        watchlists_db=db,
        collections_db=outputs,
    )
    assert delivery.adapters == {"email": "failed", "chatbook": "successful"}
    smtp.assert_not_called()


async def test_interrupted_send_before_stage_update_still_needs_confirmation(daily):
    db, outputs, frozen, scheduler = daily
    frozen["output_prefs"] = academic_delivery.output_preferences({"email": True})
    first = await academic_delivery.fulfill_radar_briefing(db, frozen, collections_db=outputs, scheduler=scheduler)
    attempt = db.get_latest_briefing_attempt(occurrence_id=first.occurrence_id, artifact_version=1, adapter="email")
    db.transition_briefing_attempt(attempt.id, expected_states={"queued"}, state="sending")
    with pytest.raises(ValueError, match="unknown_delivery_confirmation_required"):
        await briefing_delivery.schedule_briefing_delivery(
            occurrence=db.get_briefing_occurrence(first.occurrence_id),
            audio_task_id=None,
            watchlists_db=db,
            scheduler=scheduler,
            requested_adapters={"email"},
        )
    state = await briefing_delivery.deliver_briefing_occurrence(
        occurrence_id=first.occurrence_id,
        watchlists_db=db,
        collections_db=outputs,
    )
    assert state.delivery_status == "unknown"
