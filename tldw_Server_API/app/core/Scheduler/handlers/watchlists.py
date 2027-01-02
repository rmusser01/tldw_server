"""
Scheduler task handler for Watchlists runs.

Task names:
- 'watchlist_run'
- 'watchlist_radar_run'
- 'watchlists_enrich_output'
- 'watchlists_deliver_briefing'
Inputs expected in payload:
  payload = {
    'inputs': { 'watchlist_job_id': <int> },
    'user_id': '<user id>',
    'tenant_id': 'default' | str
  }

The handler creates a scrape_run row, performs a minimal fetch→ingest stub
and then updates run status and job history (last_run_at/next_run_at). When the
real scraping is implemented, this stub can be replaced with the actual pipeline.
"""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, nullcontext
from datetime import date, datetime, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.Scheduler.base.registry import task
from tldw_Server_API.app.core.Usage.llm_roots import llm_call_root
from tldw_Server_API.app.core.Watchlists import briefing_delivery, output_enrichment_handler
from tldw_Server_API.app.core.Watchlists.academic_delivery import queued_slot_current
from tldw_Server_API.app.core.Watchlists.pipeline import WatchlistScheduleGeneration, run_radar_job, run_watchlist_job


def _utcnow_iso() -> str:
    return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()


def _compute_next_run(cron: str | None, timezone_str: str | None) -> str | None:
    if not cron:
        return None
    try:
        from apscheduler.triggers.cron import CronTrigger
        tz = (timezone_str or "UTC")
        trigger = CronTrigger.from_crontab(cron, timezone=tz)
        now = datetime.now(trigger.timezone)
        nxt = trigger.get_next_fire_time(None, now)
        return nxt.isoformat() if nxt else None
    except Exception:
        return None


RADAR_HANDLER = "watchlist_radar_run"
RADAR_QUEUE = "watchlists_radar_v1"


@task(name="watchlist_run", max_retries=0, timeout=3600, queue="watchlists")
async def watchlist_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep unversioned workers and generic schedules on the feed path."""
    if "radar_occurrence" in payload:
        return {"status": "skipped", "run_id": None}
    return await _run_job(payload)


@task(name=RADAR_HANDLER, max_retries=0, timeout=3600, queue=RADAR_QUEUE)
async def watchlist_radar_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Accept only scheduled and catch-up slots frozen by a Radar-capable producer."""
    occurrence = payload.get("radar_occurrence")
    if (
        not isinstance(occurrence, dict)
        or occurrence.get("trigger") not in ("scheduled", "catchup")
        or not all(isinstance(occurrence.get(k), str) and occurrence[k]
                   for k in ("scheduled_for", "local_time", "timezone", "occurrence_id"))
        or not isinstance(occurrence.get("slot"), str)
        or not occurrence.get("generation")
        or occurrence["generation"] != payload.get("watchlist_schedule_id")
        or not payload.get("watchlist_job_revision")
    ):
        raise ValueError("invalid_radar_occurrence")
    if date.fromisoformat(occurrence["slot"]).isoformat() != occurrence["slot"]:
        raise ValueError("invalid_radar_slot")
    return await _run_job(payload, occurrence)


async def _run_job(payload: dict[str, Any], occurrence: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate ownership and the recurring generation for either Watchlists queue."""
    inputs = payload.get("inputs") or {}
    if not isinstance(inputs, dict):
        raise ValueError("watchlist_run: inputs must be a dict")
    job_id = inputs.get("watchlist_job_id")
    if not job_id:
        raise ValueError("watchlist_run: missing watchlist_job_id")
    user_id = payload.get("user_id")
    if user_id is None:
        raise ValueError("watchlist_run: missing user_id")
    try:
        uid_int = int(user_id)
    except Exception:
        raise ValueError("watchlist_run: user_id must be int-like") from None

    if await blocked_owners.owner_blocked_async(uid_int):
        return {"status": "skipped", "reason": blocked_owners.OWNER_BLOCKED_REASON}

    tenant_id = payload.get("tenant_id")
    if tenant_id is not None:
        tenant_id = str(tenant_id)
    expected = None
    if any(key in payload for key in ("watchlist_schedule_id", "watchlist_schedule_cron", "watchlist_job_revision")):
        schedule_id = payload.get("watchlist_schedule_id")
        cron = payload.get("watchlist_schedule_cron")
        if not isinstance(schedule_id, str) or not schedule_id or not isinstance(cron, str) or not cron.strip():
            raise ValueError("watchlist_run: invalid recurring schedule reference")
        revision = None
        if "watchlist_job_revision" in payload:
            revision = payload["watchlist_job_revision"]
            if not isinstance(revision, str) or not revision:
                raise ValueError("watchlist_run: invalid recurring schedule revision")
        expected = WatchlistScheduleGeneration(schedule_id, cron, revision)

    # Execute the real pipeline (handles run row creation, stats, and job history). Its LLM
    # extraction calls run for this user, whatever request started the Scheduler (TASK-13864).
    scope = get_scope()
    owner_scope: AbstractContextManager[Any]
    if scope is not None and scope.user_id == uid_int:
        owner_scope = nullcontext()
    else:
        owner_scope = scoped_context(user_id=uid_int)
    with llm_call_root(uid_int), owner_scope:
        if occurrence is None:
            result = await run_watchlist_job(uid_int, int(job_id), tenant_id=tenant_id, expected_schedule=expected)
        elif expected is None:
            raise ValueError("invalid_radar_occurrence")
        else:
            result = await run_radar_job(uid_int, int(job_id), expected_schedule=expected, occurrence=occurrence)
    status = str(result.get("status") or "succeeded")
    return {"run_id": result.get("run_id"), "status": status, "items_ingested": int(result.get("items_ingested", 0))}


@task(name="watchlists_enrich_output", max_retries=1, timeout=3600, queue="watchlists")
async def watchlists_enrich_output(payload: dict[str, Any]) -> dict[str, Any]:
    """Run deferred enrichment for a generated watchlist output."""
    output_id = payload.get("output_id")
    if output_id is None:
        raise ValueError("watchlists_enrich_output: missing output_id")
    user_id = payload.get("user_id")
    if user_id is None:
        raise ValueError("watchlists_enrich_output: missing user_id")
    try:
        output_id_int = int(output_id)
        user_id_int = int(user_id)
    except Exception:
        raise ValueError("watchlists_enrich_output: output_id and user_id must be int-like") from None

    if await blocked_owners.owner_blocked_async(user_id_int):
        with scoped_context(user_id=user_id_int, is_admin=False):
            output_enrichment_handler.mark_enrichment_skipped(
                output_id=output_id_int, user_id=user_id_int, reason=blocked_owners.OWNER_BLOCKED_REASON
            )
        return {"status": "skipped", "reason": blocked_owners.OWNER_BLOCKED_REASON}

    grouping_config = payload.get("grouping_config")
    if grouping_config is not None and not isinstance(grouping_config, dict):
        raise ValueError("watchlists_enrich_output: grouping_config must be a dict when provided")
    summary_config = payload.get("summary_config")
    if summary_config is not None and not isinstance(summary_config, dict):
        raise ValueError("watchlists_enrich_output: summary_config must be a dict when provided")

    with scoped_context(user_id=user_id_int, is_admin=False), llm_call_root(user_id_int):
        status = await output_enrichment_handler.enrich_output(
            output_id=output_id_int,
            user_id=user_id_int,
            grouping_config=grouping_config,
            summary_config=summary_config,
            retry_transient=True,
        )
    return {"output_id": output_id_int, "status": status}


@task(name="watchlists_deliver_briefing", max_retries=0, timeout=300, queue="watchlists")
async def watchlists_deliver_briefing(payload: dict[str, Any]) -> dict[str, Any]:
    """Deliver ready artifacts for one owned briefing occurrence."""
    try:
        user_id = int(payload["user_id"])
        occurrence_id = int(payload["occurrence_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("watchlists_deliver_briefing: invalid user_id or occurrence_id") from exc
    requested = payload.get("requested_adapters") or []
    confirmed = payload.get("confirmed_unknown_adapters") or []
    if not isinstance(requested, list) or not isinstance(confirmed, list):
        raise ValueError("watchlists_deliver_briefing: adapter lists must be lists")
    reason = None
    if await blocked_owners.owner_blocked_async(user_id):
        reason = blocked_owners.OWNER_BLOCKED_REASON
    elif payload.get("academic_briefing_id") and not await asyncio.to_thread(
        queued_slot_current, user_id, occurrence_id, payload["academic_briefing_id"]
    ):
        reason = "stale_radar_briefing"
    if reason:
        briefing_delivery.record_delivery_skipped(
            user_id=user_id,
            occurrence_id=occurrence_id,
            requested_adapters={str(adapter) for adapter in requested},
            reason=reason,
        )
        return {"status": "skipped", "reason": reason}
    audio_dependency_task_id = payload.get("audio_dependency_task_id")
    if audio_dependency_task_id:
        briefing_delivery.assert_audio_dependency_ready(
            user_id=user_id,
            occurrence_id=occurrence_id,
            audio_task_id=str(audio_dependency_task_id),
        )
    return await briefing_delivery.deliver_briefing_for_user(
        user_id=user_id,
        occurrence_id=occurrence_id,
        requested_adapters={str(adapter) for adapter in requested},
        confirmed_unknown_adapters={str(adapter) for adapter in confirmed},
    )
