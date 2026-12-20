"""Scheduled and manual academic discovery. No model, document or delivery side effects."""

from __future__ import annotations

import asyncio
import os
from datetime import date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from cryptography.fernet import Fernet
from loguru import logger

from ..DB_Management.research_radar import RadarStore
from ..DB_Management.Watchlists_DB import JobRow, WatchlistsDatabase
from ..DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB

if TYPE_CHECKING:
    from ..Research.discovery.models import DiscoveryResult
    from ..Research.discovery.monitoring import DiscoveryMonitor, MonitoringQuery


def now() -> datetime:
    """Clock used at the occurrence boundary."""
    return datetime.now(timezone.utc)


def enabled() -> bool:
    """Only explicitly enabled fleets with a dedicated shared key may dispatch."""
    if os.getenv("RESEARCH_RADAR_ENABLED", "").lower() not in {"1", "true", "yes", "on"}:
        return False
    try:
        Fernet(os.environ["RESEARCH_RADAR_CONTINUATION_KEY"].encode())
    except (ValueError, KeyError):
        return False
    return True


def _reader() -> DiscoveryMonitor:
    from ..Research.discovery.service import ResearchDiscoveryService

    if not enabled():
        raise RuntimeError("radar_disabled")
    return ResearchDiscoveryService().monitoring(os.environ["RESEARCH_RADAR_CONTINUATION_KEY"].encode())


def next_due(schedule: dict[str, str], after: datetime) -> datetime:
    """One daily slot. Choose the earlier fold and first valid minute after a gap."""
    zone = ZoneInfo(schedule["timezone"])
    wall = time.fromisoformat(schedule["local_time"])
    day = after.astimezone(zone).date()
    for delta in range(3):
        target = datetime.combine(day + timedelta(days=delta), wall)
        for minute in range(1440):
            local = target + timedelta(minutes=minute)
            utc = local.replace(tzinfo=zone, fold=0).astimezone(timezone.utc)
            if utc.astimezone(zone).replace(tzinfo=None) == local:
                if utc > after:
                    return utc
                break
    raise ValueError("invalid_schedule")


def _query(spec: dict[str, Any], provider: str, start: date, end: date, size: int) -> MonitoringQuery:
    from ..Research.discovery.monitoring import MonitoringQuery

    fields = dict(spec["query"])
    fields.pop("providers")
    return MonitoringQuery.model_validate(
        {**fields, "provider": provider, "start": start, "end": end, "page_size": size}
    )


def _validated(spec: dict[str, Any], *, confirming: bool = True) -> dict[str, Any]:
    """Validate all providers before the first request. Never silently drop a filter."""
    query = spec["query"]
    providers = query["providers"]
    if not providers or len(set(providers)) != len(providers):
        raise ValueError("invalid_providers")
    today = now().date()
    for provider in providers:
        normalized = _query(spec, provider, today, today, 1)
    ids = sorted(spec.get("confirmed_ids", []))
    expected = (["A"] if query.get("orcid") else []) + (["S"] if query.get("issn") else [])
    if (ids or confirming) and [i[:1] for i in ids] != expected:
        raise ValueError("confirm_exact_identities")
    query = normalized.model_dump(exclude={"provider", "start", "end", "page_size"}, exclude_none=True)
    return {**spec, "query": {**query, "providers": providers}, "confirmed_ids": ids}


def _record(item: DiscoveryResult) -> dict[str, Any]:
    """Retain the provider version and evidence without carrying download candidates."""
    provider = item.primary_provider
    aliases = {
        k: v for k, v in {"doi": item.doi, "pmid": item.pmid, "pmcid": item.pmcid, "arxiv": item.arxiv_id}.items() if v
    }
    if provider == "openalex":
        aliases[provider] = item.provider_ids["openalex_id"].removeprefix("https://openalex.org/")
    return {
        "provider": provider,
        "record_id": aliases[provider],
        "aliases": aliases,
        "provider_ids": item.provider_ids,
        "title": item.title,
        "abstract": item.abstract,
        "published_at": item.published_at,
        "updated_at": item.updated_at,
        "url": item.canonical_url,
        "authors": list(item.authors),
        "metadata": item.safe_metadata,
        "adapter_version": item.adapter_version,
    }


async def preview(db: WatchlistsDatabase, spec: dict[str, Any]) -> dict[str, Any]:
    """Preview at most five works per provider without taking a snapshot."""
    spec = _validated(spec, confirming=False)
    if spec["confirmed_ids"]:
        raise ValueError("confirm_exact_identities")
    reader = _reader()
    end = now().date()
    limits = spec["limits"]
    start = end - timedelta(days=limits["initial_days"] - 1)
    samples = {}
    for provider in spec["query"]["providers"]:
        query = _query(spec, provider, start, end, min(5, limits["works_per_run"]))
        page = await reader.page(str(db.user_id), query, confirmed_ids=tuple(spec["confirmed_ids"]))
        samples[provider] = {
            "status": page.status,
            "identities": page.identities,
            "truncated": page.status != "complete",
            "results": [_record(item) for item in page.results],
        }
        if page.identities and page.status in ("complete", "more"):
            from .radar_confirmation import generate

            samples[provider]["identity_token"] = generate(str(db.user_id), spec["query"], sorted(page.identities))
    return {"query": spec["query"], "providers": samples}


def _attach(store: RadarStore, row: dict[str, Any]) -> dict[str, Any]:
    """Treat a failed registration as pending until the persisted linkage checks out."""
    from ...services.workflows_scheduler import delete_linked_watchlist_schedule, register_watchlist_schedule

    if row["status"] == "active":
        return row
    db = store.db
    job = db.get_job(row["job_id"])
    current = store.get(row["id"])
    if current["revision"] != row["revision"] or current["status"] != row["status"]:
        return current
    try:
        if row["status"] == "deleted":
            delete_linked_watchlist_schedule(job)
            db.set_job_schedule_id(job.id, None, expected_job=job)
            return row
        register_watchlist_schedule(
            db, job, timezone=job.schedule_timezone or "UTC", force=job.wf_schedule_id == row["generation"]
        )
        job = db.get_job(job.id)
        sid = job.wf_schedule_id
        if not sid or sid == row["generation"]:
            return row
        saved = WorkflowsSchedulerDB(user_id=int(db.user_id)).get_schedule(sid)
        if (
            not saved
            or str(saved.user_id) != str(db.user_id)
            or saved.managed_watchlist_job_id != job.id
            or saved.cron != job.schedule_expr
            or saved.timezone != job.schedule_timezone
            or not saved.enabled
        ):
            return row
    except (OSError, RuntimeError, ValueError, KeyError):
        logger.warning("Radar attachment pending for job {}", job.id)
        return row
    if row["status"] != "pending":
        return row
    return store.activate(row["id"], row["revision"], sid, next_due(row["spec"]["schedule"], now()).isoformat())


async def create_monitor(db: WatchlistsDatabase, spec: dict[str, Any]) -> dict[str, Any]:
    """Confirm once, including retries after the schedule store was unavailable."""
    if not enabled():
        raise RuntimeError("radar_disabled")
    spec = _validated(spec)
    key = spec.pop("confirmation_key")
    token = spec.pop("identity_token", None)
    store = RadarStore(db)
    existing = await asyncio.to_thread(store.confirmed, spec, key)
    if existing:
        return await asyncio.to_thread(_attach, store, existing) if existing["status"] == "pending" else existing
    if spec["confirmed_ids"]:
        from .radar_confirmation import verify

        verify(str(db.user_id), spec["query"], spec["confirmed_ids"], token)
    row = await asyncio.to_thread(store.create, spec, key)
    return await asyncio.to_thread(_attach, store, row) if row["status"] == "pending" else row


async def patch_monitor(
    db: WatchlistsDatabase, monitor_id: str, revision: int, changes: dict[str, Any]
) -> dict[str, Any]:
    if not enabled():
        raise RuntimeError("radar_disabled")
    store = RadarStore(db)
    old = await asyncio.to_thread(store.get, monitor_id)
    changes = dict(changes)
    if (old["status"] == "deleted") != changes.pop("restore", False):
        raise RuntimeError("invalid_restore")
    paused = changes.pop("paused", old["status"] == "paused")
    if "query" in changes and changes["query"] != old["spec"]["query"]:
        changes.setdefault("confirmed_ids", [])
    spec = _validated({**old["spec"], **changes})
    token = spec.pop("identity_token", None)
    if spec["confirmed_ids"] and any(spec[k] != old["spec"].get(k) for k in ("query", "confirmed_ids")):
        from .radar_confirmation import verify

        verify(str(db.user_id), spec["query"], spec["confirmed_ids"], token)
    row = await asyncio.to_thread(store.change, monitor_id, revision, spec, "paused" if paused else "pending")
    return await asyncio.to_thread(_attach, store, row)


async def delete_monitor(db: WatchlistsDatabase, monitor_id: str, revision: int) -> dict[str, Any]:
    if not enabled():
        raise RuntimeError("radar_disabled")
    store = RadarStore(db)
    old = await asyncio.to_thread(store.get, monitor_id)
    if old["status"] == "deleted":
        raise RuntimeError("already_archived")
    row = await asyncio.to_thread(store.change, monitor_id, revision, old["spec"], "deleted")
    return await asyncio.to_thread(_attach, store, row)


async def check_now(db: WatchlistsDatabase, job_id: int, request_id: str) -> dict[str, Any]:
    """Manual checks never acknowledge the next scheduled slot."""
    row = await asyncio.to_thread(RadarStore(db).for_job, job_id)
    if not row:
        raise KeyError("monitor_not_found")
    return await execute(db, job_id, {"trigger": "manual", "slot": request_id, "generation": row["generation"]})


def _window(spec: dict[str, Any], prior: dict[str, Any], day: date, budget: int) -> dict[str, Any]:
    """Freeze the entire window before the first request, including first-run intent."""
    if "start" in prior:
        return prior
    watermark = prior.get("watermark")
    start = (
        date.fromisoformat(watermark) - timedelta(days=2)
        if watermark
        else day - timedelta(days=spec["limits"]["initial_days"] - 1)
    )
    end = min(max(start, day), start + timedelta(days=30))
    return {
        "watermark": watermark,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "baseline": not watermark,
        "size": min(50, budget),
        "continuation": None,
    }


async def _collect(
    store: RadarStore, row: dict[str, Any], run_id: int, provider: str, reader: DiscoveryMonitor, budget: int, day: date
) -> dict[str, Any]:
    spec = row["spec"]
    checkpoint = await asyncio.to_thread(store.committed, run_id, provider)
    if checkpoint.get("status") in {"complete", "catching_up"}:
        return checkpoint
    version, prior = await asyncio.to_thread(store.progress, row, provider)
    if prior.get("retry_at") and datetime.fromisoformat(prior["retry_at"]) > now():
        return {"status": "rate_limited", "retry_at": prior["retry_at"], "count": 0, "new_count": 0}
    state = _window(spec, prior, day, budget)
    if state["size"] > budget:
        state = {**state, "size": budget, "continuation": None}
    baseline = state["baseline"]

    async def commit(records: list[dict[str, Any]], reset: bool = False, coverage: dict[str, Any] | None = None) -> int:
        nonlocal version
        added = await asyncio.to_thread(
            store.save_page,
            row,
            run_id,
            provider,
            version,
            state,
            records,
            baseline=baseline,
            reset=reset,
            coverage=coverage,
        )
        version += 1
        return added

    if state != prior:
        await commit([], True)
    query = _query(spec, provider, date.fromisoformat(state["start"]), date.fromisoformat(state["end"]), state["size"])
    info: dict[str, Any] = {
        "start": state["start"],
        "end": state["end"],
        "baseline": baseline,
        "new_count": checkpoint.get("new_count", 0),
        "count": checkpoint.get("count", 0),
    }
    for _ in range(12):
        if info["count"] + query.page_size > budget:
            break
        if not enabled():
            raise RuntimeError("radar_disabled")
        try:
            page = await reader.page(
                store.owner,
                query,
                state["continuation"],
                confirmed_ids=tuple(spec.get("confirmed_ids", ())),
                durable=True,
            )
        except ValueError as error:
            if str(error) != "invalid_continuation":
                raise
            state["continuation"] = None
            await commit([], True)
            return {**info, "status": "expired"}
        if page.status not in ("more", "complete"):
            if page.status in ("stalled", "incomplete"):
                state["continuation"] = None
                await commit([], True)
            if page.status == "rate_limited":
                state["retry_at"] = _retry_at(page.retry_after)
                info["retry_at"] = state["retry_at"]
                await commit([])
            return {**info, "status": page.status}
        records = [_record(record) for record in page.observations]
        previous = state
        done = page.status == "complete"
        if done:
            state = {"watermark": max(state["end"], state.get("watermark") or "")}
        else:
            state = {**state, "continuation": page.continuation}
        try:
            page_status = ("complete" if query.end >= day else "catching_up") if done else "more"
            info["new_count"] += await commit(records, done, {**info, "status": page_status})
        except ValueError as error:
            if str(error) != "duplicate_page":
                raise
            state = {**previous, "continuation": None}
            await commit([], True)
            return {**info, "status": "incomplete"}
        info["count"] += len(records)
        if done:
            return {**info, "status": "complete" if query.end >= day else "catching_up"}
    return {**info, "status": "more"}


def _retry_at(value: str | None) -> str:
    """Honor bounded numeric or HTTP-date backoff without persisting provider messages."""
    from email.utils import parsedate_to_datetime

    at = now()
    try:
        if value and value.isdigit():
            delay = int(value)
        elif value:
            delay = int((parsedate_to_datetime(value) - at).total_seconds())
        else:
            delay = 60
    except (ValueError, TypeError, OverflowError):
        delay = 60
    return (at + timedelta(seconds=max(1, min(86400, delay)))).isoformat()


def freeze_occurrence(job: JobRow, slot: str, trigger: str) -> dict[str, str]:
    """Resolve the nominal UTC instant before either scheduled or catch-up queue admission."""
    if not job.wf_schedule_id or not job.schedule_expr or trigger not in {"scheduled", "catchup"}:
        raise ValueError("invalid_occurrence")
    minute, hour, *calendar = job.schedule_expr.split()
    if calendar != ["*", "*", "*"]:
        raise ValueError("invalid_schedule")
    zone = job.schedule_timezone or "UTC"
    schedule = {"timezone": zone, "local_time": f"{int(hour):02d}:{int(minute):02d}"}
    midnight = datetime.combine(date.fromisoformat(slot), time.min, ZoneInfo(zone)).astimezone(timezone.utc)
    instant = next_due(schedule, midnight - timedelta(seconds=1))
    return {
        "trigger": trigger,
        "generation": job.wf_schedule_id,
        "slot": slot,
        "occurrence_id": f"{job.user_id}/{job.id}/{slot}",
        "scheduled_for": instant.isoformat(),
        **schedule,
    }


async def execute(db: WatchlistsDatabase, job_id: int, occurrence: dict[str, str]) -> dict[str, Any]:
    """Run one frozen occurrence. Retry and cancellation share the ordinary run ledger."""
    reader = _reader()
    store = RadarStore(db)
    row = await asyncio.to_thread(store.for_job, job_id)
    if not row or row["status"] != "active" or occurrence["generation"] != row["generation"]:
        raise RuntimeError("inactive_monitor")
    trigger = occurrence["trigger"]
    if trigger not in ("manual", "scheduled", "catchup") or not 0 < len(occurrence["slot"]) <= 128:
        raise ValueError("invalid_occurrence")
    at = now()
    schedule = row["spec"]["schedule"]
    nominal = at
    if trigger == "manual":
        occurrence = {**occurrence, "slot": "manual:" + occurrence["slot"]}
    else:
        slot = date.fromisoformat(occurrence["slot"])
        if slot.isoformat() != occurrence["slot"] or slot > at.astimezone(ZoneInfo(schedule["timezone"])).date():
            raise ValueError("invalid_slot")
        frozen = freeze_occurrence(await asyncio.to_thread(db.get_job, job_id), occurrence["slot"], trigger)
        if any(frozen.get(k) != v for k, v in occurrence.items()):
            raise ValueError("invalid_occurrence")
        nominal = datetime.fromisoformat(frozen["scheduled_for"])
        if nominal > at:
            raise ValueError("premature_slot")
        occurrence = frozen
    run_id, replay = await asyncio.to_thread(store.admit, row, occurrence, at)
    if replay is not None:
        return replay
    try:
        providers = row["spec"]["query"]["providers"]
        cap = row["spec"]["limits"]["works_per_run"]
        coverage: dict[str, Any] = {}
        for i, provider in enumerate(providers):
            budget = cap // len(providers) + int((i + run_id) % len(providers) < cap % len(providers))
            if not budget:
                coverage[provider] = {"status": "budget", "count": 0, "new_count": 0}
                continue
            coverage[provider] = await _collect(store, row, run_id, provider, reader, budget, nominal.date())
        found = sum(c["count"] for c in coverage.values())
        added = sum(c["new_count"] for c in coverage.values())
        complete = sum(c["status"] == "complete" for c in coverage.values())
        usable = found or any(c["status"] in ("more", "catching_up", "complete") for c in coverage.values())
        status = "succeeded" if complete == len(providers) else "partial" if usable else "failed"
        stats = {
            "run_id": run_id,
            "status": status,
            "items_found": found,
            "items_ingested": 0,
            "new_count": added,
            "providers": coverage,
            "occurrence": occurrence,
            "revision": row["revision"],
            "complete_empty": status == "succeeded" and not found,
        }
        due = None
        if trigger != "manual":
            due = next_due(schedule, nominal).isoformat()
        await asyncio.to_thread(store.finish, row, run_id, stats, at, due)
        return stats
    except (RuntimeError, KeyError) as exc:
        await asyncio.to_thread(store.cancel, run_id)
        if isinstance(exc, KeyError) or str(exc) in {"stale_monitor", "cancelled", "stale_progress", "radar_disabled"}:
            return {"run_id": run_id, "status": "cancelled"}
        raise


async def check_health(db: WatchlistsDatabase) -> dict[str, Any]:
    """Repair pending links and reserve one catch-up per overdue slot, independently of cron."""
    from ...services.research_radar_health import submit_catchup

    if not enabled():
        return {}
    store = RadarStore(db)
    at = now()
    queued = 0
    offset = 0
    lag = 0
    try:
        grace = timedelta(minutes=max(0, min(1440, int(os.getenv("RESEARCH_RADAR_GRACE_MINUTES", "30")))))
    except ValueError:
        grace = timedelta(minutes=30)
    while True:
        rows = await asyncio.to_thread(store.list_monitors, 50, offset)
        for row in rows:
            if row["status"] == "pending":
                try:
                    await asyncio.to_thread(_attach, store, row)
                except (KeyError, RuntimeError):
                    logger.warning("Radar attachment changed while reconciling job {}", row["job_id"])
            if row["status"] != "active" or not row["next_run_at"]:
                continue
            due = datetime.fromisoformat(row["next_run_at"])
            lag = max(lag, int((at - due).total_seconds()))
            if at < due + grace or queued >= 10:
                continue
            slot = due.astimezone(ZoneInfo(row["spec"]["schedule"]["timezone"])).date().isoformat()
            following = next_due(row["spec"]["schedule"], due).isoformat()
            try:
                if await asyncio.to_thread(store.reserve_overdue, row, slot, at, following):
                    job = await asyncio.to_thread(db.get_job, row["job_id"])
                    if job.wf_schedule_id == row["generation"]:
                        queued += 1
                        await submit_catchup(db, job, slot)
            except (KeyError, RuntimeError, ValueError, OSError):
                logger.warning("Radar catch-up deferred for job {}", row["job_id"])
        if len(rows) < 50:
            break
        offset += len(rows)
    return {"lag_seconds": lag, "queued": queued, **await asyncio.to_thread(store.intent_summary)}
