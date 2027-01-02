"""Coordinate durable monitor changes with the Watchlists scheduling service."""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from ..core.DB_Management.research_radar import RadarStore
from ..core.DB_Management.Watchlists_DB import WatchlistsDatabase
from ..core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from ..core.Watchlists import academic_monitor


def attach_monitor(store: RadarStore, row: dict[str, Any]) -> dict[str, Any]:
    """Treat a failed registration as pending until the persisted linkage checks out."""
    from .workflows_scheduler import delete_linked_watchlist_schedule, register_watchlist_schedule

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
    return store.activate(
        row["id"],
        row["revision"],
        sid,
        academic_monitor.next_due(row["spec"]["schedule"], academic_monitor.now()).isoformat(),
    )


async def create_monitor(db: WatchlistsDatabase, spec: dict[str, Any]) -> dict[str, Any]:
    """Confirm once, including retries after the schedule store was unavailable."""
    if not academic_monitor.enabled():
        raise RuntimeError("radar_disabled")
    spec = academic_monitor._validated(spec)
    key = spec.pop("confirmation_key")
    token = spec.pop("identity_token", None)
    store = RadarStore(db)
    existing = await asyncio.to_thread(store.confirmed, spec, key)
    if existing:
        return await asyncio.to_thread(attach_monitor, store, existing) if existing["status"] == "pending" else existing
    academic_monitor._validate_analysis(spec)
    if spec["confirmed_ids"]:
        from ..core.Watchlists.radar_confirmation import verify

        verify(str(db.user_id), spec["query"], spec["confirmed_ids"], token)
    row = await asyncio.to_thread(store.create, spec, key)
    return await asyncio.to_thread(attach_monitor, store, row) if row["status"] == "pending" else row


async def patch_monitor(
    db: WatchlistsDatabase, monitor_id: str, revision: int, changes: dict[str, Any]
) -> dict[str, Any]:
    """Validate an optimistic change before replacing the linked schedule."""
    if not academic_monitor.enabled():
        raise RuntimeError("radar_disabled")
    store = RadarStore(db)
    old = await asyncio.to_thread(store.get, monitor_id)
    changes = dict(changes)
    if old["spec"].get("citation") and changes.keys() - {"paused", "restore"}:
        raise ValueError("immutable_citation")
    if (old["status"] == "deleted") != changes.pop("restore", False):
        raise RuntimeError("invalid_restore")
    paused = changes.pop("paused", old["status"] == "paused")
    if "query" in changes and changes["query"] != old["spec"]["query"]:
        changes.setdefault("confirmed_ids", [])
    spec = academic_monitor._validated({**old["spec"], **changes})
    if changes.get("analysis_enabled") is False:
        spec.pop("analysis_target", None)
    if {"analysis_enabled", "analysis_target"} & changes.keys():
        academic_monitor._validate_analysis(spec)
    token = spec.pop("identity_token", None)
    if spec["confirmed_ids"] and any(spec[k] != old["spec"].get(k) for k in ("query", "confirmed_ids")):
        from ..core.Watchlists.radar_confirmation import verify

        verify(str(db.user_id), spec["query"], spec["confirmed_ids"], token)
    row = await asyncio.to_thread(store.change, monitor_id, revision, spec, "paused" if paused else "pending")
    return await asyncio.to_thread(attach_monitor, store, row)


async def delete_monitor(db: WatchlistsDatabase, monitor_id: str, revision: int) -> dict[str, Any]:
    """Archive the monitor before disconnecting its recurring schedule."""
    if not academic_monitor.enabled():
        raise RuntimeError("radar_disabled")
    store = RadarStore(db)
    old = await asyncio.to_thread(store.get, monitor_id)
    if old["status"] == "deleted":
        raise RuntimeError("already_archived")
    row = await asyncio.to_thread(store.change, monitor_id, revision, old["spec"], "deleted")
    return await asyncio.to_thread(attach_monitor, store, row)


def _citation_spec(store: RadarStore, match_id: str, observation_id: str, options: dict[str, Any]) -> dict[str, Any]:
    """Derive the full target from retained evidence, never from submitted filters."""
    if not academic_monitor.citations_enabled():
        raise KeyError("disabled")
    watchlist_id, aliases = store.citation_seed(match_id, observation_id)
    seed = aliases["openalex"]
    return {
        "watchlist_id": watchlist_id,
        "query": {"providers": ["openalex"], "text": f"Papers citing {seed}", "cites": seed},
        "citation": {
            "match_id": match_id,
            "observation_id": observation_id,
            "openalex_id": seed,
            "direction": "citers",
            "depth": 1,
        },
        "schedule": options["schedule"],
        "limits": {
            "initial_days": options["initial_days"],
            "works_per_run": options["works_per_run"],
            "cards_per_day": 0,
        },
        "analysis_enabled": False,
        "confirmed_ids": [],
    }


async def preview_citation(
    db: WatchlistsDatabase, match_id: str, observation_id: str, options: dict[str, Any]
) -> dict[str, Any]:
    """Seal a successful counted sample only while the original evidence remains available."""
    from ..core.Watchlists.radar_confirmation import generate

    store = RadarStore(db)
    spec = await asyncio.to_thread(_citation_spec, store, match_id, observation_id, options)
    epoch = await asyncio.to_thread(store.citation_epoch)
    preview = await academic_monitor.preview(db, spec)
    sample = preview["providers"]["openalex"]
    aliases = await asyncio.to_thread(store.require_citation, spec)
    if not academic_monitor.citations_enabled():
        raise KeyError("disabled")
    seed = aliases["openalex"]
    token = (
        generate(store.owner, {"epoch": epoch, "watch": spec}, [seed])
        if sample["status"] in {"complete", "more"}
        else None
    )
    return {
        **options,
        "match_id": match_id,
        "observation_id": observation_id,
        "watchlist_id": spec["watchlist_id"],
        "provider": "openalex",
        "seed_id": seed,
        "direction": "citers",
        "depth": 1,
        "requests_per_run": 1,
        "next_run_at": preview["next_run_at"],
        "preview_token": token,
        "status": sample["status"],
        "truncated": sample["truncated"],
        "results": [
            item for item in sample["results"] if not any(item["aliases"].get(k) == v for k, v in aliases.items())
        ],
    }


async def confirm_citation(
    db: WatchlistsDatabase, match_id: str, observation_id: str, options: dict[str, Any], token: str
) -> dict[str, Any]:
    """One follow per Watchlist member, including concurrent confirmations and retries."""
    from ..core.Watchlists.radar_confirmation import verify

    store = RadarStore(db)
    spec = await asyncio.to_thread(_citation_spec, store, match_id, observation_id, options)
    epoch = await asyncio.to_thread(store.citation_epoch)
    verify(store.owner, {"epoch": epoch, "watch": spec}, [spec["citation"]["openalex_id"]], token)
    # A structured key is disjoint from the public topic monitor's string keys.
    row = await asyncio.to_thread(
        store.create, academic_monitor._validated(spec), ["citation", match_id], citation_epoch=epoch
    )
    return await asyncio.to_thread(attach_monitor, store, row) if row["status"] == "pending" else row
