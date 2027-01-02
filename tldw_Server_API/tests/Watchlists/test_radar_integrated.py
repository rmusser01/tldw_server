"""Offline pre-deployment check through the managed schedule, queue and briefing stores."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.handlers import watchlists as handlers
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler
from tldw_Server_API.app.core.Third_Party import OpenAlex
from tldw_Server_API.app.core.Watchlists import academic_monitor as radar
from tldw_Server_API.app.services import research_radar_monitors as monitors
from tldw_Server_API.app.services import workflows_scheduler as recurring


@pytest.mark.integration
@pytest.mark.asyncio
async def test_preview_to_queued_briefing_and_replay(tmp_path, monkeypatch):
    """A duplicate timer and a repeated worker invocation produce one retained output."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "schedules.db"))
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda owner: tmp_path)
    now = datetime(2026, 10, 3, 6, tzinfo=timezone.utc)
    monkeypatch.setattr(radar, "now", lambda: now)
    upstream = []

    def fetch(**kwargs):
        return {"meta": {"count": len(upstream)}, "results": list(upstream)}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    service = recurring._WFRecurringScheduler()
    monkeypatch.setattr(recurring, "get_workflows_scheduler", lambda: service)
    core = Scheduler(SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'tasks.db'}", base_path=tmp_path))
    service._core_scheduler = core
    service._may_submit_cron = AsyncMock(return_value=True)
    monkeypatch.setattr(recurring, "ensure_schedule_queue_worker", AsyncMock())
    db = WatchlistsDatabase.for_user(17)
    spec = {
        "schedule": {"local_time": "07:30", "timezone": "UTC"},
        "query": {"text": "maize", "providers": ["openalex"]},
        "limits": {"works_per_run": 4, "initial_days": 7, "cards_per_day": 1},
    }
    preview = await radar.preview(db, spec)
    assert not RadarStore(db).list_monitors()
    spec.update(watchlist_id=db.ensure_default_watchlist().id, confirmation_key="reviewed", analysis_enabled=False)
    monitor = await monitors.create_monitor(db, spec)
    assert monitor["next_run_at"] == preview["next_run_at"]
    assert (await monitors.create_monitor(db, spec))["id"] == monitor["id"]
    assert (await radar.check_now(db, monitor["job_id"], "baseline"))["complete_empty"]
    upstream.append(
        {
            "id": "https://openalex.org/W123",
            "doi": "10.1234/fixture",
            "title": "Local maize trial",
            "publication_date": "2026-10-03",
            "abstract_inverted_index": {"maize": [0]},
        }
    )
    now = datetime.fromisoformat(preview["next_run_at"])
    job = db.get_job(monitor["job_id"])
    await core.start(start_workers=False)
    try:
        for _ in range(2):
            await service._run_schedule(
                job.wf_schedule_id,
                17,
                expected_cron=(job.schedule_expr, job.schedule_timezone, False, "default"),
                scheduled_for=now,
            )
        assert await core.backend.dequeue_atomic("watchlists", "legacy") is None
        task = await core.backend.dequeue_atomic("watchlists_radar_v1", "current")
        assert task and task.handler == "watchlist_radar_run"
        assert await core.backend.dequeue_atomic("watchlists_radar_v1", "duplicate") is None
        result = await handlers.watchlist_radar_run(task.payload)
        assert result["status"] == "succeeded"
        receipt = db.get_briefing_occurrence_for_run(result["run_id"])
        assert receipt.artifact_status == "ready" and receipt.delivery_status == "not_configured"
        assert receipt.selected_count == 1
        frozen = BriefingStore(db).for_run(result["run_id"])
        assert frozen["selected"][0]["title"] == "Local maize trial"
        upstream.clear()
        assert await handlers.watchlist_radar_run(task.payload) == result
        assert db.get_briefing_occurrence_for_run(result["run_id"]).output_id == receipt.output_id
        output = CollectionsDatabase.for_user(17).get_output_artifact(receipt.output_id)
        assert "Local maize trial" in (tmp_path / output.storage_path).read_text()
    finally:
        await core.stop()
