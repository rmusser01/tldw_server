"""Academic discovery and recoverable publication of scheduled selections."""

from __future__ import annotations

import asyncio
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from cryptography.fernet import Fernet
from loguru import logger

from ..DB_Management.backends.base import DatabaseError
from ..DB_Management.research_radar import RadarStore
from ..DB_Management.Watchlists_DB import JobRow, WatchlistsDatabase
from ..testing import env_flag_enabled
from .radar_confirmation import continuation_key

if TYPE_CHECKING:
    from ..Research.discovery.models import DiscoveryResult
    from ..Research.discovery.monitoring import DiscoveryMonitor, MonitoringQuery


# Read finished days again, because papers appear in searches after their publication date.
# arXiv announces Friday afternoon submissions on Monday evening, later around holidays.
# The OpenAlex delay is an estimate. Check it against pilot data before changing it.
OVERLAP_DAYS = {"arxiv": 7, "openalex": 14}


def now() -> datetime:
    """Clock used at the occurrence boundary."""
    return datetime.now(timezone.utc)


def enabled() -> bool:
    """On unless an operator turns Radar off or the server has no usable sealing key."""
    if not env_flag_enabled("RESEARCH_RADAR_ENABLED", default=True):
        return False
    try:
        Fernet(continuation_key())
    except ValueError:
        return False
    return True


def citations_enabled() -> bool:
    """Require separate operator approval for recurring citation requests."""
    return enabled() and os.getenv("RESEARCH_RADAR_CITATIONS_ENABLED", "").lower() in {"1", "true", "yes", "on"}


def _reader() -> DiscoveryMonitor:
    from ..Research.discovery.service import ResearchDiscoveryService

    if not enabled():
        raise RuntimeError("radar_disabled")
    return ResearchDiscoveryService().monitoring(continuation_key())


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
    query: MonitoringQuery = MonitoringQuery.model_validate(
        {**fields, "provider": provider, "start": start, "end": end, "page_size": size}
    )
    return query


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
    preprint = re.fullmatch(r"10\.48550/arxiv\.(.+?)(?:v[0-9]+)?", item.doi or "", re.IGNORECASE)
    if preprint:
        # arXiv registers this DOI for the preprint itself, but arXiv's own records omit it.
        del aliases["doi"]
        aliases.setdefault("arxiv", preprint[1].lower())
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
    result = {"query": spec["query"], "providers": samples}
    if spec.get("schedule"):
        result["next_run_at"] = next_due(spec["schedule"], now()).isoformat()
    return result


def _validate_analysis(spec: dict[str, Any]) -> None:
    """Require a disclosed, configured target before enabling analysis."""
    from .academic_cards import settings

    if not spec.get("analysis_enabled"):
        if spec.get("analysis_target"):
            raise ValueError("analysis_disabled")
        return
    config = settings()
    target = {"provider": config["provider"], "model": config["model"]}
    if not all(target.values()) or not config["cards_per_day"] or spec.get("analysis_target") != target:
        raise ValueError("analysis_target_changed")


async def check_now(db: WatchlistsDatabase, job_id: int, request_id: str) -> dict[str, Any]:
    """Manual checks never acknowledge the next scheduled slot."""
    row = await asyncio.to_thread(RadarStore(db).for_job, job_id)
    if not row:
        raise KeyError("monitor_not_found")
    return await execute(db, job_id, {"trigger": "manual", "slot": request_id, "generation": row["generation"]})


def _window(spec: dict[str, Any], prior: dict[str, Any], provider: str, day: date, budget: int) -> dict[str, Any]:
    """Freeze the entire window before the first request, including first-run intent."""
    if "start" in prior:
        return prior
    watermark = prior.get("watermark")
    if watermark:
        closed = date.fromisoformat(watermark)
        # Older papers than the silent first window are history, not news.
        floor = date.fromisoformat(prior["floor"]) if "floor" in prior else closed - timedelta(days=2)
        start = max(floor, closed - timedelta(days=OVERLAP_DAYS[provider]))
    else:
        floor = start = day - timedelta(days=spec["limits"]["initial_days"] - 1)
    end = min(max(start, day), start + timedelta(days=30))
    return {
        "watermark": watermark,
        "floor": floor.isoformat(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "baseline": not watermark,
        # Half the limit leaves room to read on after a page that held only a few new papers.
        "size": min(50, budget if spec.get("citation") else max(1, budget // 2)),
        "continuation": None,
    }


async def _collect(
    store: RadarStore, row: dict[str, Any], run_id: int, provider: str, reader: DiscoveryMonitor, budget: int, day: date
) -> dict[str, Any]:
    spec = row["spec"]
    citation = spec.get("citation")
    if citation:
        if not citations_enabled():
            return {"status": "disabled", "count": 0, "new_count": 0}
        try:
            await asyncio.to_thread(store.require_citation, spec)
        except KeyError:
            return {"status": "seed_unavailable", "count": 0, "new_count": 0}
    checkpoint = await asyncio.to_thread(store.committed, run_id, provider)
    # A citation checkpoint includes the request reservation, even if the worker died before commit.
    if checkpoint.get("status") in {"complete", "catching_up"} or (citation and checkpoint):
        return checkpoint
    version, prior = await asyncio.to_thread(store.progress, row, provider)
    if prior.get("retry_at") and datetime.fromisoformat(prior["retry_at"]) > now():
        return {"status": "rate_limited", "retry_at": prior["retry_at"], "count": 0, "new_count": 0}
    state = _window(spec, prior, provider, day, budget)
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

    if state != prior and not citation:
        await commit([], True)
    query = _query(spec, provider, date.fromisoformat(state["start"]), date.fromisoformat(state["end"]), state["size"])
    info: dict[str, Any] = {
        "start": state["start"],
        "end": state["end"],
        "baseline": baseline,
        "new_count": checkpoint.get("new_count", 0),
        "count": checkpoint.get("count", 0),
        "retained": checkpoint.get("retained", 0),
        "skipped": checkpoint.get("skipped", 0),
    }
    # Retry an interrupted slice once in the same run. A citation watch has only one request.
    restarted = bool(citation)
    if citation:
        # Atomically fence dispatch and reserve the only request. On an uncertain outcome
        # a different occurrence retries this window with the original continuation.
        await commit([], state != prior, {**info, "status": "incomplete"})
    for _ in range(1 if citation else 12):
        # The limit covers papers that are not stored yet. Reading the overlap again only costs requests.
        if info["retained"] + query.page_size > budget:
            break
        if not enabled() or (citation and not citations_enabled()):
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
        if citation and not citations_enabled():
            raise RuntimeError("radar_disabled")
        if page.status not in ("more", "complete"):
            if page.status in ("stalled", "incomplete"):
                state = {**state, "continuation": page.restart}
                await commit([], True)
                if not restarted:
                    restarted = True
                    continue
            if page.status == "rate_limited":
                state["retry_at"] = _retry_at(page.retry_after)
                info["retry_at"] = state["retry_at"]
                await commit([])
            return {**info, "status": page.status}
        records = [_record(record) for record in page.observations]
        previous = state
        done = page.status == "complete"
        if done:
            state = {
                "watermark": max(state["end"], state.get("watermark") or ""),
                "floor": state.get("floor", state["start"]),
            }
        else:
            state = {**state, "continuation": page.continuation}
        try:
            page_status = ("complete" if query.end >= day else "catching_up") if done else "more"
            await commit(records, done, {**info, "skipped": info["skipped"] + page.skipped, "status": page_status})
        except ValueError as error:
            if str(error) != "duplicate_page":
                raise
            state = {**previous, "continuation": page.restart}
            await commit([], True)
            if restarted:
                return {**info, "status": "incomplete"}
            restarted = True
            continue
        info = await asyncio.to_thread(store.committed, run_id, provider)
        if done:
            return info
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


async def publish_selection(db: WatchlistsDatabase, key: str) -> None:
    """Hand off committed content. An interrupted handoff is resumed by health checks."""
    from ..DB_Management.research_radar_briefings import BriefingStore
    from .academic_delivery import fulfill_radar_briefing
    from .briefing_fulfillment import audio_refused

    store = BriefingStore(db)
    try:
        lease = await asyncio.to_thread(store.claim, key, now())
        if not lease:
            return
        try:
            snapshot = await asyncio.to_thread(store.get, key)
            result = await fulfill_radar_briefing(db, snapshot)
        except (KeyError, ValueError) as exc:
            if str(exc) != "stale_radar_briefing" and not isinstance(exc, KeyError):
                raise
            await asyncio.to_thread(store.complete, key, lease, "cancelled")
            return
        if audio_refused(result.stages) or result.stages.get("deliver", {}).get("code") == "delivery_enqueue_failed":
            # Nothing was queued, so keep the handoff pending. A health sweep retries when the lease expires.
            logger.warning("Radar audio or delivery not queued. Retrying after the handoff lease")
            return
        await asyncio.to_thread(store.complete, key, lease, result.artifact_status)
    except (DatabaseError, RuntimeError, OSError, ValueError) as exc:
        # Collection is committed. Do not convert a failed publication into a failed search.
        logger.warning("Radar handoff deferred after {}", type(exc).__name__)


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
        if replay.get("academic_briefing_id"):
            await publish_selection(db, replay["academic_briefing_id"])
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
        # Keep a slot due when every provider failed, so health checks retry it within their three
        # attempts. A citation watch may ask only once per day.
        retry = status == "failed" and not row["spec"].get("citation")
        due = None
        if trigger != "manual" and not retry:
            due = next_due(schedule, nominal).isoformat()
        preferences = {}
        if trigger == "scheduled":
            from .academic_delivery import output_preferences

            preferences = output_preferences(row["spec"].get("delivery") or {})
        await asyncio.to_thread(store.finish, row, run_id, stats, at, due, preferences)
        if stats.get("academic_briefing_id"):
            await publish_selection(db, stats["academic_briefing_id"])
        return stats
    except (RuntimeError, KeyError) as exc:
        await asyncio.to_thread(store.cancel, run_id)
        if isinstance(exc, KeyError) or str(exc) in {"stale_monitor", "cancelled", "stale_progress", "radar_disabled"}:
            return {"run_id": run_id, "status": "cancelled"}
        raise
