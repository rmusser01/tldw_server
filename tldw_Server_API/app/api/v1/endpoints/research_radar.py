"""Private, capability-gated academic monitoring alongside Watchlists feeds."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from typing import Annotated, Any

from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    User,
    check_rate_limit,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
    require_api_key_scope,
    require_expected_user,
)
from tldw_Server_API.app.api.v1.API_Deps.billing_deps import require_within_limit
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.content_org_deps import select_content_org
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import get_usage_event_logger
from tldw_Server_API.app.api.v1.API_Deps.storage_quota_guard import guard_storage_quota
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.schemas.research_radar_schemas import (
    AcademicMatchDetail,
    AcademicMatches,
    CitationConfirmRequest,
    CitationPreviewRequest,
    CitationPreviewResult,
    Monitor,
    MonitorCreate,
    MonitorList,
    MonitorPatch,
    MonitorPurge,
    PaperCard,
    PaperSummary,
    RadarBriefing,
    RadarExplorationRequest,
    RadarExplorationResult,
    RadarFeedback,
    RadarFeedbackCleared,
    RadarHandoff,
    RadarHandoffResult,
    RadarObservation,
    RadarPassageLocator,
    RadarPassageRequest,
    RadarPassageResult,
    RadarPreview,
    RadarPreviewResult,
    RadarRankingConsent,
    RadarRankingRequest,
    RadarRankingResult,
    RadarTrends,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_cursor_pagination_meta, build_offset_pagination_meta
from tldw_Server_API.app.api.v1.utils.research_radar_errors import radar_errors
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import WORKSPACES_WRITE_RATE_LIMIT
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_CREATE, MEDIA_READ
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
from tldw_Server_API.app.core.DB_Management.research_radar_handoff import HandoffStore
from tldw_Server_API.app.core.DB_Management.research_radar_ranking import RankingStore
from tldw_Server_API.app.core.DB_Management.research_radar_trends import TrendStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Research.discovery import exploration
from tldw_Server_API.app.core.Third_Party import firecrawl_research
from tldw_Server_API.app.core.Watchlists import (
    academic_cards,
    academic_handoff,
    academic_monitor,
    academic_passages,
    academic_ranking,
    academic_trends,
)
from tldw_Server_API.app.core.Watchlists.radar_confirmation import continuation_key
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


class _RadarRoute(APIRoute):
    """Keep submitted questions, excerpts and intents out of validation diagnostics."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Preserve existing monitor validation and redact only the reader request bodies."""
        handler: Callable[[Request], Coroutine[Any, Any, Response]] = super().get_route_handler()
        if not self.path.endswith(
            (
                "/explore",
                "/inspect",
                "/inspect/resolve",
                "/citation-watch",
                "/citation-watch/preview",
                "/ranking",
                "/feedback",
                "/feedback/reset",
            )
        ):
            return handler

        async def private_request(request: Request) -> Response:
            """Suppress rejected values, including malformed JSON and unexpected fields."""
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(422, "invalid_radar_reader_request") from None

        return private_request


router = APIRouter(prefix="/watchlists/academic", dependencies=[Depends(_require_enabled)], route_class=_RadarRoute)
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
        "settings": {
            **academic_cards.settings(),
            "ranking_enabled": academic_ranking.enabled(),
            "trends_enabled": academic_trends.enabled(),
            "citations_enabled": academic_monitor.citations_enabled(),
            "exploration_enabled": exploration.enabled(),
            "external_passages_enabled": firecrawl_research.inspection_enabled(),
        },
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
        tokens = Fernet(continuation_key())
    except ValueError:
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


@router.get(
    "/matches/{match_id}/observations/{observation_id}",
    response_model=RadarObservation,
    dependencies=[Depends(require_expected_user), *_read],
)
def get_observation(
    match_id: ResourceID, observation_id: ResourceID, db: OwnerDB, response: Response
) -> dict[str, Any]:
    """Resolve the authorized evidence link even after the current card changes."""
    response.headers["Cache-Control"] = "no-store"
    with radar_errors():
        return HandoffStore(db).observation(match_id, observation_id)


@router.post(
    "/matches/{match_id}/observations/{observation_id}/explore",
    response_model=RadarExplorationResult,
    dependencies=[
        Depends(require_expected_user),
        *_read,
        Depends(check_rate_limit),
        Depends(rbac_rate_limit("research.discovery.search")),
    ],
)
async def explore_paper(
    match_id: ResourceID,
    observation_id: ResourceID,
    payload: RadarExplorationRequest,
    db: OwnerDB,
    response: Response,
) -> dict[str, Any]:
    """Explore one retained observation without mutating the monitor or its evidence."""

    async def resolve() -> dict[str, Any]:
        """Check current access without holding a transaction across network I/O."""
        if not exploration.enabled():
            raise HTTPException(404, "radar_exploration_disabled")
        with radar_errors():
            return await asyncio.to_thread(
                HandoffStore(db).observation, match_id, observation_id, require_identity=True
            )

    async def revalidate() -> dict[str, str]:
        """Use newer aliases only for local filtering, never to change the seed."""
        current = await resolve()
        return await asyncio.to_thread(RadarStore(db).work_aliases, current["work_id"])

    evidence = await resolve()
    try:
        data = await exploration.explore(evidence["record"]["aliases"], revalidate=revalidate, **payload.model_dump())
    except exploration.FirecrawlError as exc:
        raise HTTPException(exc.status_code, "radar_exploration_unavailable") from None
    response.headers["Cache-Control"] = "no-store"
    return {"match_id": match_id, "observation_id": observation_id, "mode": payload.mode, **data}


_inspect = [
    Depends(require_expected_user),
    *_read,
    Depends(RequirePermission(MEDIA_READ)),
    Depends(check_rate_limit),
    Depends(rbac_rate_limit("research.discovery.search")),
]
_passage_path = "/matches/{match_id}/observations/{observation_id}/inspect"


async def _read_passages(
    db: WatchlistsDatabase,
    media_db: Any,
    match_id: str,
    observation_id: str,
    response: Response,
    payload: RadarPassageRequest | RadarPassageLocator,
) -> dict[str, Any]:
    """Resolve an exact selection and keep private excerpts out of client caches."""
    if isinstance(payload, RadarPassageRequest):
        source = payload.source
        fields = payload.model_dump()
    else:
        source = "local"
        fields = {"locator": payload.model_dump()}
    with radar_errors():
        try:
            data = await academic_passages.inspect(HandoffStore(db), media_db, match_id, observation_id, **fields)
        except PermissionError:
            raise HTTPException(403, "radar_media_unavailable") from None
        except firecrawl_research.FirecrawlError as exc:
            raise HTTPException(exc.status_code, "radar_passages_unavailable") from None
    response.headers["Cache-Control"] = "no-store"
    return {
        "match_id": match_id,
        "observation_id": observation_id,
        "source": source,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        **data,
    }


@router.post(_passage_path, response_model=RadarPassageResult, dependencies=_inspect)
async def inspect_paper(
    match_id: ResourceID,
    observation_id: ResourceID,
    payload: RadarPassageRequest,
    db: OwnerDB,
    response: Response,
    media_db: Any = Depends(get_media_db_for_user),
) -> dict[str, Any]:
    """Find passages in one paper, without acquiring or saving any full text."""
    return await _read_passages(db, media_db, match_id, observation_id, response, payload)


@router.post(_passage_path + "/resolve", response_model=RadarPassageResult, dependencies=_inspect)
async def resolve_passage(
    match_id: ResourceID,
    observation_id: ResourceID,
    payload: RadarPassageLocator,
    db: OwnerDB,
    response: Response,
    media_db: Any = Depends(get_media_db_for_user),
) -> dict[str, Any]:
    """Recheck access and the original locator. Never re-run the query or call a provider."""
    return await _read_passages(db, media_db, match_id, observation_id, response, payload)


_storage_limit = require_within_limit(LimitCategory.STORAGE_MB, 1)


async def _check_download_storage(
    payload: RadarHandoff,
    request: Request,
    response: Response,
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    x_tldw_org_id: int | None = Header(None, alias="X-TLDW-Org-Id"),
    org_id: int | None = Query(None, description="Organization ID"),
) -> None:
    """Keep attachment-only recovery available after a completed download fills storage."""
    if payload.confirm_full_text:
        await guard_storage_quota(request, response, current_user)
        await _storage_limit(response, principal, x_tldw_org_id, org_id)


HANDOFF_QUOTAS = [
    Depends(select_content_org),
    Depends(_check_download_storage),
    Depends(require_within_limit(LimitCategory.API_CALLS_DAY, 1)),
]


@router.post(
    "/handoff",
    response_model=RadarHandoffResult,
    dependencies=[
        Depends(require_expected_user),
        *_read,
        _write,
        Depends(RequirePermission(MEDIA_READ, MEDIA_CREATE)),
        Depends(check_rate_limit),
        Depends(rbac_rate_limit("media.create")),
        Depends(WORKSPACES_WRITE_RATE_LIMIT),
        *HANDOFF_QUOTAS,
    ],
)
async def handoff(
    payload: RadarHandoff,
    request: Request,
    background_tasks: BackgroundTasks,
    db: OwnerDB,
    current_user: User = Depends(get_request_user),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: Any = Depends(get_chacha_db_for_user),
    usage_log: Any = Depends(get_usage_event_logger),
    jm: Any = Depends(try_get_job_manager),
) -> dict[str, Any]:
    """Import selected papers and attach to an authorized private Research Workspace."""
    with radar_errors():
        return await academic_handoff.handoff(
            db,
            **payload.model_dump(),
            current_user=current_user,
            media_db=media_db,
            chacha_db=chacha_db,
            request=request,
            background_tasks=background_tasks,
            usage_log=usage_log,
            jm=jm,
        )


@router.post(
    "/matches/{match_id}/observations/{observation_id}/citation-watch/preview",
    response_model=CitationPreviewResult,
    dependencies=[
        Depends(require_expected_user),
        *_read,
        Depends(check_rate_limit),
        Depends(rbac_rate_limit("research.discovery.search")),
    ],
)
async def preview_citation_watch(
    match_id: ResourceID, observation_id: ResourceID, payload: CitationPreviewRequest, db: OwnerDB, response: Response
) -> dict[str, Any]:
    """Sample incoming citations without persisting a watch or its baseline."""
    response.headers["Cache-Control"] = "no-store"
    with radar_errors():
        return await research_radar_monitors.preview_citation(db, match_id, observation_id, payload.model_dump())


@router.post(
    "/matches/{match_id}/observations/{observation_id}/citation-watch",
    response_model=Monitor,
    dependencies=[Depends(require_expected_user), *_read, _write, Depends(rbac_rate_limit("watchlists.create"))],
)
async def confirm_citation_watch(
    match_id: ResourceID, observation_id: ResourceID, payload: CitationConfirmRequest, db: OwnerDB, response: Response
) -> dict[str, Any]:
    """Schedule the exact retained work and limits the reader previewed."""
    response.headers["Cache-Control"] = "no-store"
    with radar_errors():
        return await research_radar_monitors.confirm_citation(
            db,
            match_id,
            observation_id,
            payload.model_dump(exclude={"confirm", "preview_token"}),
            payload.preview_token,
        )


_feedback = [Depends(require_expected_user), *_read, _write, Depends(rbac_rate_limit("watchlists.update"))]
_ranking_quota = require_within_limit(LimitCategory.API_CALLS_DAY, 1)


@router.post("/feedback", response_model=RadarFeedback, dependencies=_feedback)
def update_feedback(payload: RadarFeedback, db: OwnerDB, response: Response) -> RadarFeedback:
    """Save one explicit judgment. Ordinary reading never trains the ranking."""
    response.headers["Cache-Control"] = "no-store"
    if not academic_ranking.enabled() and payload.rating is not None:
        raise HTTPException(404, "radar_ranking_disabled")
    with radar_errors():
        RankingStore(db).vote(payload.watchlist_id, payload.match_id, payload.rating)
    return payload


@router.post("/feedback/reset", response_model=RadarFeedbackCleared, dependencies=_feedback)
def reset_feedback(payload: RadarRankingConsent, db: OwnerDB, response: Response) -> dict[str, int]:
    """Permit erasure even while scoring is switched off."""
    response.headers["Cache-Control"] = "no-store"
    with radar_errors():
        count = RankingStore(db).reset(payload.watchlist_id)
    return {"watchlist_id": payload.watchlist_id, "cleared": count}


@router.post(
    "/ranking",
    response_model=RadarRankingResult,
    dependencies=[
        Depends(require_expected_user),
        *_read,
        Depends(RequirePermission(MEDIA_READ)),
        Depends(check_rate_limit),
        Depends(rbac_rate_limit("embeddings.create")),
        Depends(_ranking_quota),
    ],
)
async def rank_updates(
    payload: RadarRankingRequest, db: OwnerDB, response: Response, notes: Any = Depends(get_chacha_db_for_user)
) -> dict[str, Any]:
    """Run a single bounded evaluation without altering the date cursor or saved briefings."""
    response.headers["Cache-Control"] = "no-store"
    with radar_errors():
        try:
            return await academic_ranking.rank(RankingStore(db), payload.watchlist_id, notes, payload.workspace_id)
        except PermissionError:
            raise HTTPException(403, "radar_ranking_forbidden") from None


@router.get(
    "/monitors/{monitor_id}/trends",
    response_model=RadarTrends,
    dependencies=[Depends(require_expected_user), *_read],
)
def publication_trends(
    monitor_id: ResourceID,
    db: OwnerDB,
    response: Response,
    days: int = Query(7, ge=7, le=30),
    offset: int = Query(0, ge=0, le=20000),
) -> dict[str, Any]:
    """Read a bounded publication comparison without starting a monitoring or citation run."""
    response.headers["Cache-Control"] = "no-store"
    if not academic_trends.enabled():
        raise HTTPException(404, "radar_trends_disabled")
    if days not in (7, 30):
        raise HTTPException(422, "invalid_trend_period")
    with radar_errors():
        return academic_trends.compare(
            TrendStore(db).snapshot(monitor_id),
            monitor_id,
            days=days,
            today=datetime.now(timezone.utc).date(),
            offset=offset,
        )
