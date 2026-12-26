"""Adapt immutable Research Radar selections to Watchlists briefing fulfillment."""

from __future__ import annotations

import asyncio
import html
import json
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

from ..DB_Management.research_radar import RadarStore
from . import academic_monitor
from .briefing_contract import BRIEFING_PIPELINE_KEY, normalize_briefing_output_prefs

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..DB_Management.Collections_DB import CollectionsDatabase
    from ..DB_Management.Watchlists_DB import WatchlistsDatabase
    from .briefing_fulfillment import FulfillmentResult


async def account_recipients(user_id: int) -> list[str]:
    """Resolve only the owner's current mailbox. Missing mail must not block Chatbook."""
    from loguru import logger

    from ..AuthNZ.exceptions import DatabaseError
    from ..AuthNZ.repos.users_repo import AuthnzUsersRepo

    try:
        repo = await AuthnzUsersRepo.from_pool()
        account = await repo.get_user_by_id(user_id)
    except (DatabaseError, OSError, RuntimeError) as exc:
        logger.warning("Radar mailbox lookup failed ({})", type(exc).__name__)
        return []
    if not account or not account.get("is_active", True) or account.get("security_locked_at"):
        return []
    address = account.get("email")
    return [address] if isinstance(address, str) and address else []


def output_preferences(delivery: dict[str, Any]) -> dict[str, Any]:
    """Freeze only explicit opt-ins. The owner's mailbox is resolved at delivery."""
    pipeline = {
        "selection": {"max_items": delivery.get("max_items", 10)},
        "audio": {"enabled": delivery.get("audio") is True},
        "delivery": {channel: {"enabled": delivery.get(channel) is True} for channel in ("email", "chatbook")},
    }
    return normalize_briefing_output_prefs({BRIEFING_PIPELINE_KEY: pipeline}, scheduled=True).output_prefs


def read_snapshot(db: WatchlistsDatabase, key: str) -> dict[str, Any]:
    """Always resolve the selection in the authenticated owner's catalog."""
    from ..DB_Management.research_radar_briefings import BriefingStore

    return dict(BriefingStore(db).get(key))


def require_current(db: WatchlistsDatabase, reference: Mapping[str, Any], job_id: int) -> None:
    """Fence each publication against a changed slot, revision, owner or disabled fleet."""
    try:
        row = RadarStore(db).get(reference["monitor_id"])
        job = db.get_job(job_id)
        slot = reference["occurrence"]
        if (
            academic_monitor.enabled()
            and row["status"] == "active"
            and row["revision"] == reference["revision"]
            and row["generation"] == slot["generation"]
            and job.active
            and job.id == row["job_id"]
            and job.watchlist_id == row["watchlist_id"]
            and db.get_watchlist(row["watchlist_id"]).status == "active"
            and json.loads(job.scope_json or "{}") == {"academic_monitor_id": row["id"]}
            and slot == academic_monitor.freeze_occurrence(job, slot["slot"], "scheduled")
        ):
            return
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("stale_radar_briefing") from exc
    raise ValueError("stale_radar_briefing")


def queued_slot_current(user_id: int, occurrence_id: int, briefing_id: str) -> bool:
    """Check the durable contract again when a queued audio or delivery task starts."""
    from ..DB_Management.Watchlists_DB import WatchlistsDatabase

    db = WatchlistsDatabase.for_user(user_id)
    try:
        occurrence = db.get_briefing_occurrence(occurrence_id)
        reference = json.loads(occurrence.contract_json)["academic"]
        require_current(db, reference, occurrence.job_id)
        return bool(reference["id"] == briefing_id)
    except (KeyError, TypeError, ValueError):
        return False


async def fulfill_radar_briefing(
    db: WatchlistsDatabase,
    snapshot: dict[str, Any],
    *,
    collections_db: CollectionsDatabase | None = None,
    scheduler: Any | None = None,
    tenant_id: str | None = None,
) -> FulfillmentResult:
    """Replay the original run and selection even when recovery has a new run ID."""
    from ..DB_Management.Collections_DB import CollectionsDatabase
    from .briefing_fulfillment import fulfill_watchlist_briefing
    from .pipeline import _resolve_watchlist_tenant_id

    frozen = await asyncio.to_thread(read_snapshot, db, snapshot["id"])
    await asyncio.to_thread(require_current, db, frozen, frozen["job_id"])
    run = await asyncio.to_thread(db.get_run, frozen["run_id"])
    if run.job_id != frozen["job_id"] or frozen["status"] not in {"partial", "succeeded"}:
        raise ValueError("stale_radar_briefing")
    job = await asyncio.to_thread(db.get_job, run.job_id)
    if collections_db is None:
        collections_db = await asyncio.to_thread(CollectionsDatabase.for_user, db.user_id)
    if collections_db is None or str(collections_db.user_id) != str(db.user_id):
        raise ValueError("radar_owner_mismatch")
    return await fulfill_watchlist_briefing(
        user_id=int(db.user_id),
        job=job,
        run=run,
        watchlists_db=db,
        collections_db=collections_db,
        scheduler=scheduler,
        tenant_id=_resolve_watchlist_tenant_id(tenant_id),
        academic_snapshot=frozen,
    )


def source_counts(snapshot: Mapping[str, Any]) -> dict[str, int]:
    """Translate provider coverage for legacy status readers and status audio."""
    counts = {"succeeded": 0, "failed": 0, "deferred": 0}
    for provider in snapshot["providers"].values():
        status = provider["status"]
        if status == "complete":
            counts["succeeded"] += 1
        elif status in {"budget", "more", "catching_up", "rate_limited", "backoff"}:
            counts["deferred"] += 1
        else:
            counts["failed"] += 1
    return counts


def _source_url(value: str | None) -> str:
    """Allow only ordinary web links in exported Markdown."""
    if not value:
        return ""
    try:
        parsed = urlsplit(value)
        if parsed.scheme in {"https", "http"} and parsed.hostname and not parsed.username:
            return quote(value, safe=":/?&=%#+,;@")
    except ValueError:
        return ""
    return ""


def briefing_items(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build text and speech from frozen verified claims, never from suggestions."""
    items = []
    for paper in snapshot["selected"]:
        observation = paper["observation"]
        card = paper["card"]
        claims = card.get("claims", []) if card["status"] == "ready" else []
        summary = " ".join(
            f"{claim['field'].replace('_', ' ').capitalize()}: {claim['text']}"
            for claim in claims
            if claim["evidence_version"] == observation["id"]
        )
        items.append(
            {
                "title": paper["title"],
                "url": _source_url(observation.get("url")),
                "published_at": observation.get("published_at"),
                "summary": summary or f"Analysis: {card['status']}.",
                "match_id": paper["id"],
                "evidence_version": observation["id"],
                "card_version": card.get("version"),
            }
        )
    return items


def _markdown(value: str) -> str:
    """Keep untrusted observation text inside a single paragraph."""
    return re.sub(r"([\\*_`\[\]!])", r"\\\1", html.escape(" ".join(value.split()), quote=False))


def render_markdown(snapshot: Mapping[str, Any], items: list[dict[str, Any]]) -> str:
    """Render coverage, source links and omissions without a new model call."""
    slot = snapshot["occurrence"]["slot"]
    coverage = ", ".join(f"{name} ({row['status']})" for name, row in snapshot["providers"].items())
    pending = sum(paper["card"]["status"] in {"pending", "deferred"} for paper in snapshot["selected"])
    lines = [
        f"# Research Radar · {slot}",
        "",
        f"[Monitor {snapshot['monitor_id'][:12]}](/watchlists?watchlist={snapshot['watchlist_id']}&tab=monitors)",
        "",
        f"Coverage {snapshot['status']} · {coverage}",
        "",
        f"{len(items)} selected · {snapshot['omitted_count']} omitted · {pending} pending analysis",
        "",
    ]
    if not items:
        lines.extend(["No new papers in the available results.", ""])
    for index, (paper, item) in enumerate(zip(snapshot["selected"], items, strict=True), 1):
        title = _markdown(item["title"])
        link = f"[{title}]({item['url']})" if item["url"] else title
        lines.extend(
            [
                f"{index}. {link} · Discovered {paper['first_seen'][:10]}",
                f"   {_markdown(item['summary'])}",
                "",
            ]
        )
    lines.append(f"[View all results in Updates](/watchlists?watchlist={snapshot['watchlist_id']}&tab=updates)")
    return "\n".join(lines)
