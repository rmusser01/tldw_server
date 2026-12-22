"""Coordinate private, recoverable Research Radar imports across independent stores."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from loguru import logger

from ..AuthNZ.permissions import MEDIA_CREATE, MEDIA_READ
from ..AuthNZ.repos.rbac_repo import AuthnzRbacRepo
from ..AuthNZ.settings import get_settings
from ..DB_Management.backends.base import DatabaseError
from ..DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from ..DB_Management.media_db.errors import DatabaseError as MediaError
from ..DB_Management.research_radar_handoff import Claim, HandoffStore
from ..DB_Management.Watchlists_DB import WatchlistsDatabase
from ..Ingestion_Media_Processing.radar_handoff import RadarMediaResult, import_radar_media
from . import academic_monitor
from .academic_workspace import attach_workspace_media, workspace_available, workspace_private

_STORAGE_ERRORS = (DatabaseError, CharactersRAGDBError, MediaError, sqlite3.Error, OSError, RuntimeError, ValueError)
_LEASE_EXPIRED = {"status": "failed", "reason": "lease_expired"}


def _media_allowed(owner: str, *, read_only: bool = False) -> bool:
    """Refresh role grants after provider I/O without extending the request credential."""
    if get_settings().AUTH_MODE == "single_user":
        return True
    repo = AuthnzRbacRepo()
    uid = int(owner)
    try:
        permissions = set(repo.get_effective_permissions(uid))
        required = {MEDIA_READ} if read_only else {MEDIA_READ, MEDIA_CREATE}
        if required <= permissions or "*" in permissions:
            return True
        return any(role["name"] == "admin" for role in repo.get_user_roles(uid))
    except _STORAGE_ERRORS as exc:
        logger.warning("Unable to verify Radar Media grants ({})", type(exc).__name__)
        return False


async def _authorized(chacha_db: Any, owner: str, workspace_id: str) -> bool:
    """Recheck current destination availability independently from import receipts."""
    return (
        academic_monitor.enabled()
        and await asyncio.to_thread(_media_allowed, owner)
        and await asyncio.to_thread(workspace_available, chacha_db, workspace_id, owner_id=owner)
        and await workspace_private(owner, workspace_id)
    )


async def _publish(
    ledger: HandoffStore,
    claim: Claim,
    media: RadarMediaResult,
    chacha_db: Any,
    media_db: Any,
    workspace_id: str,
    jm: Any,
) -> dict[str, Any]:
    """Save a recoverable Media receipt even if subsequent authorization fails."""
    if media.media_id is None or media.status not in {"existing", "added"}:
        return {"status": media.status, "reason": media.reason}
    try:
        await asyncio.to_thread(ledger.save_media, claim, media.media_id)
        if not await _authorized(chacha_db, ledger.owner, workspace_id):
            return {"status": "restricted"}
        await asyncio.to_thread(ledger.check_claim, claim)
        source = await asyncio.to_thread(
            attach_workspace_media,
            chacha_db,
            media_db,
            owner_id=ledger.owner,
            workspace_id=workspace_id,
            media_id=media.media_id,
            version_number=media.version_number,
            match_id=claim.match_id,
            observation_id=claim.observation_id,
            jm=jm,
        )
        await asyncio.to_thread(ledger.save_attachment, claim, workspace_id, media.media_id, source.source_id)
    except KeyError as exc:
        return _LEASE_EXPIRED if exc.args == ("lease_lost",) else {"status": "restricted"}
    except PermissionError as exc:
        return {"status": "restricted", "reason": "media_changed" if str(exc) == "media_version_changed" else None}
    except _STORAGE_ERRORS as exc:
        logger.warning("Radar source registration failed ({})", type(exc).__name__)
        return {"status": "failed", "reason": "attachment_failed"}
    return {
        "status": ("existing" if source.existing else media.status) if source.state == "ready" else source.state,
        "source_id": source.source_id,
        "reason": "source_failed" if source.state == "failed" else None,
        "media_id": media.media_id,
        "observation_href": f"/api/v1/watchlists/academic/matches/{claim.match_id}/observations/{claim.observation_id}",
    }


async def handoff(
    db: WatchlistsDatabase,
    *,
    workspace_id: str,
    confirm_full_text: bool,
    selections: list[dict[str, str]],
    current_user: Any,
    media_db: Any,
    chacha_db: Any,
    request: Any,
    background_tasks: Any,
    usage_log: Any,
    jm: Any,
) -> dict[str, Any]:
    """Preserve input order and never trust a caller-supplied provider, owner or URL."""
    ledger = HandoffStore(db)
    if not (ledger.owner == str(current_user.id) == media_db.client_id == chacha_db.client_id):
        raise KeyError("owner_mismatch")
    if not await _authorized(chacha_db, ledger.owner, workspace_id):
        raise KeyError("workspace_unavailable")

    outcomes: list[dict[str, Any]] = [dict(selection, status="failed") for selection in selections]
    batch_lease = uuid4().hex
    pending: dict[str, list[Claim]] = {}
    memberships: dict[int, Claim] = {}
    try:
        for index, selection in enumerate(selections):
            try:
                claim = await asyncio.to_thread(
                    ledger.claim, selection, datetime.now(timezone.utc), batch_lease=batch_lease
                )
            except KeyError:
                outcomes[index]["reason"] = "evidence_unavailable"
                continue
            if claim is None:
                outcomes[index].update(status="processing", reason="import_in_progress")
                continue
            group = pending.setdefault(claim.work_id, [])
            if group and group[0].observation_id != claim.observation_id:
                outcomes[index]["reason"] = "version_conflict"
            else:
                group.append(claim)
                memberships[index] = claim
        if pending:
            groups = list(pending.values())
            expired: set[str] = set()

            async def authorize(index: int) -> bool:
                """Stop a queued download if access or retention changed during an earlier item."""
                try:
                    if not await _authorized(chacha_db, ledger.owner, workspace_id):
                        return False
                    # A purged Watchlist must not invalidate a sibling's retained copy.
                    for claim in groups[index]:
                        try:
                            await asyncio.to_thread(ledger.check_claim, claim)
                            return True
                        except KeyError as exc:
                            if exc.args == ("lease_lost",):
                                expired.add(claim.work_id)
                    return False
                except KeyError:
                    return False
                except _STORAGE_ERRORS as exc:
                    logger.warning("Unable to verify pending Radar import ({})", type(exc).__name__)
                    return False

            records = [dict(group[0].record, existing_media_id=group[0].media_id) for group in groups]
            results = await import_radar_media(
                records,
                db=media_db,
                current_user=current_user,
                request=request,
                background_tasks=background_tasks,
                usage_log=usage_log,
                allow_download=confirm_full_text,
                authorize=authorize,
            )
            by_work = dict(zip(pending, results, strict=True))
            for index, claim in memberships.items():
                result = by_work[claim.work_id]
                if result.status == "restricted" and claim.work_id in expired:
                    outcomes[index].update(_LEASE_EXPIRED)
                    continue
                outcomes[index].update(await _publish(ledger, claim, result, chacha_db, media_db, workspace_id, jm))
    finally:
        for group in pending.values():
            try:
                await asyncio.to_thread(ledger.release, group[0])
            except _STORAGE_ERRORS as exc:
                logger.warning("Radar lease will expire after cleanup failure ({})", type(exc).__name__)
    return {"outcomes": outcomes}
