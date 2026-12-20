"""Private, capability-gated academic monitoring alongside Watchlists feeds."""

from __future__ import annotations

import json
import os
from typing import Annotated, Any

from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, Depends, HTTPException, Path, Query

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    check_rate_limit,
    get_request_user,
    rbac_rate_limit,
    require_api_key_scope,
)
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.schemas.research_radar_schemas import (
    AcademicMatchDetail,
    AcademicMatches,
    Monitor,
    MonitorCreate,
    MonitorList,
    MonitorPatch,
    MonitorPurge,
    PaperCard,
    PaperSummary,
    RadarBriefing,
    RadarPreview,
    RadarPreviewResult,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_cursor_pagination_meta, build_offset_pagination_meta
from tldw_Server_API.app.api.v1.utils.research_radar_errors import radar_errors
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import academic_cards, academic_monitor
from tldw_Server_API.app.services import research_radar_monitors


def _require_enabled() -> None:
    """Hide Radar while the fleet lacks support for the new job scope."""
    if not academic_monitor.enabled():
        raise HTTPException(404, "research_radar_disabled")


def _owner_db(
    user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> WatchlistsDatabase:
    """Reject mismatched owner contexts even for administrators."""
    if str(user.id) != db.user_id:
        raise HTTPException(403, "radar_owner_mismatch")
    return db


router = APIRouter(prefix="/watchlists/academic", dependencies=[Depends(_require_enabled)])
OwnerDB = Annotated[WatchlistsDatabase, Depends(_owner_db)]
ResourceID = Annotated[str, Path(min_length=1, max_length=128)]
_read = [Depends(require_api_key_scope("read")), Depends(rbac_rate_limit("watchlists.read"))]
_write = Depends(require_api_key_scope("write"))
_delete = [_write, Depends(rbac_rate_limit("watchlists.delete"))]


@router.post(
    "/preview",
    response_model=RadarPreviewResult,
    dependencies=[*_read, Depends(check_rate_limit), Depends(rbac_rate_limit("research.discovery.search"))],
)
async def preview(payload: RadarPreview, db: OwnerDB) -> dict[str, Any]:
    """Sample the selected providers without scheduling or storing results."""
    with radar_errors():
        return await academic_monitor.preview(db, payload.model_dump(mode="json", exclude_none=True))


@router.post("/monitors", response_model=Monitor, dependencies=[_write, Depends(rbac_rate_limit("watchlists.create"))])
async def create_monitor(payload: MonitorCreate, db: OwnerDB) -> dict[str, Any]:
    """Confirm one monitor and its recoverable schedule attachment."""
    with radar_errors():
        return await research_radar_monitors.create_monitor(db, payload.model_dump(mode="json", exclude_none=True))


@router.get("/monitors", response_model=MonitorList, dependencies=_read)
def list_monitors(
    db: OwnerDB, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=2**31 - 1)
) -> dict[str, Any]:
    """List the current owner's monitors without issuing a separate count query."""
    with radar_errors():
        rows = RadarStore(db).list_monitors(limit + 1, offset)
    return {
        "items": rows[:limit],
        "settings": academic_cards.settings(),
        "pagination": build_offset_pagination_meta(
            limit=limit,
            offset=offset,
            has_more=len(rows) > limit,
        ),
    }


@router.get("/monitors/{monitor_id}", response_model=Monitor, dependencies=_read)
def get_monitor(monitor_id: ResourceID, db: OwnerDB) -> dict[str, Any]:
    """Return the current revision and health for one monitor."""
    with radar_errors():
        return RadarStore(db).get(monitor_id)


@router.patch(
    "/monitors/{monitor_id}",
    response_model=Monitor,
    dependencies=[_write, Depends(rbac_rate_limit("watchlists.update"))],
)
async def patch_monitor(monitor_id: ResourceID, payload: MonitorPatch, db: OwnerDB) -> dict[str, Any]:
    """Edit, pause, resume or restore one revision."""
    changes = payload.model_dump(mode="json", exclude={"revision"}, exclude_none=True)
    with radar_errors():
        return await research_radar_monitors.patch_monitor(db, monitor_id, payload.revision, changes)


@router.delete("/monitors/{monitor_id}", response_model=Monitor, dependencies=_delete)
async def delete_monitor(
    monitor_id: ResourceID, db: OwnerDB, revision: int = Query(ge=1, le=2**63 - 1)
) -> dict[str, Any]:
    """Stop collection and retain evidence until an explicit purge."""
    with radar_errors():
        return await research_radar_monitors.delete_monitor(db, monitor_id, revision)


@router.post("/monitors/{monitor_id}/purge", dependencies=_delete)
def purge_monitor(monitor_id: ResourceID, payload: MonitorPurge, db: OwnerDB) -> dict[str, Any]:
    """Purge the confirmed revision while retaining shared memberships."""
    with radar_errors():
        return RadarStore(db).purge(monitor_id, payload.revision)


@router.get("/matches", response_model=AcademicMatches, dependencies=_read)
def list_matches(
    db: OwnerDB,
    watchlist_id: int | None = Query(None, ge=1, le=2**63 - 1),
    run_id: int | None = Query(None, ge=1, le=2**63 - 1),
    limit: int = Query(50, ge=1, le=100),
    cursor: str | None = Query(None, min_length=1, max_length=512, pattern=r"^[A-Za-z0-9_-]+={0,2}$"),
) -> dict[str, Any]:
    """Page one Watchlist or run using an expiring, owner-bound continuation."""
    if (watchlist_id is None) == (run_id is None):
        raise HTTPException(422, "select_watchlist_or_run")
    try:
        tokens = Fernet(os.environ["RESEARCH_RADAR_CONTINUATION_KEY"].encode())
    except (KeyError, ValueError):
        raise HTTPException(503, "radar_cursor_unavailable") from None
    scope = ["radar-matches-v1", db.user_id, watchlist_id, run_id]
    offset = 0
    if cursor:
        try:
            binding, offset = json.loads(tokens.decrypt(cursor.encode("ascii"), ttl=86400))
            if binding != scope or type(offset) is not int or offset < 0:
                raise ValueError
        except (InvalidToken, TypeError, ValueError):
            raise HTTPException(422, "invalid_match_cursor") from None
    with radar_errors():
        rows = RadarStore(db).matches(watchlist_id=watchlist_id, run_id=run_id, limit=limit + 1, offset=offset)
    next_cursor = None
    if len(rows) > limit:
        next_cursor = tokens.encrypt(json.dumps([scope, offset + limit]).encode()).decode()
    return {
        "items": rows[:limit],
        "pagination": build_cursor_pagination_meta(
            limit=limit,
            cursor=cursor,
            next_cursor=next_cursor,
        ),
    }


@router.get("/matches/{match_id}", response_model=AcademicMatchDetail, dependencies=_read)
def get_match(match_id: ResourceID, db: OwnerDB) -> dict[str, Any]:
    """Resolve authorized evidence against durable observations."""
    with radar_errors():
        return RadarStore(db).match(match_id)


@router.get("/cards", response_model=PaperSummary, dependencies=_read)
def card_summary(db: OwnerDB, watchlist_id: int = Query(ge=1, le=2**63 - 1)) -> dict[str, Any]:
    """Report the analysis backlog independently of provider health."""
    with radar_errors():
        return CardStore(db).summary(watchlist_id)


@router.post(
    "/matches/{match_id}/retry",
    response_model=PaperCard,
    dependencies=[_write, Depends(rbac_rate_limit("watchlists.update"))],
)
def retry_card(match_id: ResourceID, db: OwnerDB) -> dict[str, Any]:
    """Retry failed analysis without re-running discovery or resetting the allowance."""
    with radar_errors():
        return CardStore(db).retry(match_id)


@router.get("/monitors/{monitor_id}/briefing", response_model=RadarBriefing | None, dependencies=_read)
def latest_briefing(monitor_id: ResourceID, db: OwnerDB) -> dict[str, Any] | None:
    """Return the latest frozen selection and independent delivery status."""
    with radar_errors():
        return BriefingStore(db).latest(monitor_id)
