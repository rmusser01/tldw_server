"""REST endpoints for the RPG campaign/session runtime."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.security import HTTPAuthorizationCredentials
from starlette.concurrency import run_in_threadpool

import tldw_Server_API.app.api.v1.API_Deps.auth_deps as _auth_deps
import tldw_Server_API.app.api.v1.API_Deps.DB_Deps as _DB_Deps
import tldw_Server_API.app.core.AuthNZ.database as _database
import tldw_Server_API.app.core.RAG.rag_service.database_retrievers as _database_retrievers
import tldw_Server_API.app.core.Usage.llm_budget_guard as _llm_budget_guard
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    TokenScopeGuard,
    User,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_owner, get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.rpg_schemas import (
    RPGAuthoritySettingsReplaceRequest,
    RPGCampaignCreateRequest,
    RPGCampaignDetail,
    RPGCampaignListItem,
    RPGCampaignListResponse,
    RPGCampaignResponse,
    RPGCampaignUpdateRequest,
    RPGChatProposalRequest,
    RPGContextBuildRequest,
    RPGContextResponse,
    RPGEventResponse,
    RPGEventsListResponse,
    RPGPartyGrant,
    RPGPlayerAction,
    RPGPlayerMove,
    RPGProposalApplyRequest,
    RPGProposalListResponse,
    RPGProposalRejectRequest,
    RPGRecapDraft,
    RPGRecordEventsRequest,
    RPGRecordEventsResponse,
    RPGRulesLookupRequest,
    RPGRulesLookupResponse,
    RPGRulesPackRefsReplaceRequest,
    RPGRulesPackRefsResponse,
    RPGSessionCreateRequest,
    RPGSessionDetail,
    RPGSessionListItem,
    RPGSessionListResponse,
    RPGSessionResponse,
    RPGSessionUpdateRequest,
    RPGSnapshotRebuildResponse,
    RPGSnapshotResponse,
)
from tldw_Server_API.app.core.AuthNZ.auth_principal_resolver import bearer_credential
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG import adventure
from tldw_Server_API.app.core.RPG.combat import CombatAction
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.mechanics import CheckRequest, RollRequest, RollResponse
from tldw_Server_API.app.core.RPG.models import RPGCampaign
from tldw_Server_API.app.core.RPG.party import PartyService
from tldw_Server_API.app.core.RPG.rules.answering import ChatRulesAnswerGenerator, RulesAnswerOptions
from tldw_Server_API.app.core.RPG.rules.lookup import RulesLookupService
from tldw_Server_API.app.core.RPG.rules.retrieval import RulesRetrievalAdapter
from tldw_Server_API.app.core.RPG.rules.source_validation import RPGRulesSourceValidator
from tldw_Server_API.app.core.RPG.service import RPGService

router = APIRouter(prefix="/rpg", tags=["rpg"])

RPG_RULES_READ = "rpg.rules.read"
RPG_CAMPAIGNS_READ = "rpg.campaigns.read"
RPG_CAMPAIGNS_MANAGE = "rpg.campaigns.manage"
RPG_SESSIONS_READ = "rpg.sessions.read"
RPG_SESSIONS_MANAGE = "rpg.sessions.manage"
RPG_PROPOSALS_REVIEW = "rpg.proposals.review"
MEDIA_READ = "media.read"
CHAT_COMPLETIONS = "chat.completions"
CHAT_CREATE_RATE_LIMIT = "chat.create"

_answer_mode_permission_guard = RequirePermission(CHAT_COMPLETIONS)
_answer_mode_scope_guard = TokenScopeGuard(
    "any",
    require_if_present=True,
    endpoint_id=CHAT_COMPLETIONS,
    count_as="call",
)


def _read_dependencies(*scopes: str) -> list[Any]:
    """Build standard read dependency guards for RPG route scopes."""

    primary_scope = scopes[0]
    return [
        Depends(rbac_rate_limit(primary_scope)),
        Depends(RequirePermission(*scopes)),
        Depends(TokenScopeGuard("rpg", require_if_present=True, endpoint_id=primary_scope, count_as="call")),
    ]


def _write_dependencies(*scopes: str) -> list[Any]:
    """Build standard write dependency guards for RPG route scopes."""

    return _read_dependencies(*scopes)


async def _enforce_answer_mode_generation_controls(
    request: Request,
    principal: AuthPrincipal,
) -> None:
    """Apply chat permission, token-scope, budget, and rate controls for answer mode."""

    await _answer_mode_permission_guard(principal)
    await _answer_mode_scope_guard(request, credentials=_bearer_credentials_from_request(request))
    await _llm_budget_guard.enforce_llm_budget(request)
    await _auth_deps.enforce_rbac_rate_limit(request, CHAT_CREATE_RATE_LIMIT, await _database.get_db_pool())


def _bearer_credentials_from_request(request: Request) -> HTTPAuthorizationCredentials | None:
    """Extract bearer credentials from a FastAPI request if present."""

    token = bearer_credential(request.headers.get("Authorization"))
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token) if token else None


def _owner_user_id(current_user: User) -> int:
    """Return the integer owner id for the authenticated user."""

    if current_user.id_int is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid_user_id")
    return int(current_user.id_int)


def _service(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> RPGService:
    """Construct the base RPG service for non-retrieval operations."""

    return RPGService(repo=RPGRepository.initialized(db), owner_user_id=_owner_user_id(current_user))


def _rules_service(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any = Depends(get_media_db_for_user),
    collections_db: CollectionsDatabase = Depends(get_collections_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Iterator[RPGService]:
    """Yield an RPG service with rules retrieval dependencies and cleanup."""

    owner_user_id = _owner_user_id(current_user)
    validator = RPGRulesSourceValidator(media_db=media_db, collections_db=collections_db)
    media_db_path = _DB_Deps.get_media_db_path_for_rag(media_db)
    rag_retriever = _database_retrievers.MultiDatabaseRetriever(
        {"media_db": media_db_path} if media_db_path else {},
        user_id=str(owner_user_id),
        media_db=media_db,
    )
    try:
        yield RPGService(
            repo=RPGRepository.initialized(db),
            owner_user_id=owner_user_id,
            rules_source_validator=validator,
            rules_lookup_service=RulesLookupService(
                retriever=RulesRetrievalAdapter(
                    source_validator=validator,
                    rag_retriever=rag_retriever,
                ),
                answer_generator=ChatRulesAnswerGenerator(),
            ),
        )
    finally:
        close = getattr(rag_retriever, "close", None)
        if callable(close):
            close()


def _campaign_fields(campaign: RPGCampaign) -> dict[str, Any]:
    """Expose only the selected settings alongside campaign metadata."""
    return {
        "id": campaign.id,
        "title": campaign.title,
        "description": campaign.description,
        "status": campaign.status,
        "version": campaign.version,
        "created_at": campaign.created_at,
        "updated_at": campaign.updated_at,
        "default_adapter_key": campaign.default_adapter_key,
        "default_adapter_version": campaign.default_adapter_version,
        "custom_rules": campaign.settings.get("custom_rules"),
        "generation": campaign.settings.get("generation"),
    }


def _map_error(exc: Exception, *, shared: bool = False) -> HTTPException:
    """Map domain exceptions to stable RPG HTTP errors."""

    if isinstance(exc, HTTPException):  # e.g. a moderation refusal (400): already the route's answer
        return exc
    if isinstance(exc, RPGNotFoundError):
        detail = "shared_session_unavailable" if shared else str(exc)
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
    if isinstance(exc, RPGConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, (RPGValidationError, ValueError)):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="rpg_internal_error")


def _event_payload(event: Any) -> dict[str, Any]:
    """Serialize a domain event dataclass for API responses."""

    return jsonable_encoder(asdict(event))


def _proposal_payload(proposal: Any | None) -> dict[str, Any] | None:
    """Serialize a proposal dataclass for API responses."""

    if proposal is None:
        return None
    return jsonable_encoder(asdict(proposal))


def _rules_pack_refs_response(result: Any) -> RPGRulesPackRefsResponse:
    """Serialize a rules-pack replacement result."""

    return RPGRulesPackRefsResponse.model_validate(jsonable_encoder(asdict(result)))


@router.get(
    "/rules/adapters",
    dependencies=_read_dependencies(RPG_RULES_READ),
)
def list_adapters(service: RPGService = Depends(_service)) -> dict[str, Any]:
    """List supported RPG rules adapters."""

    return {"adapters": [asdict(adapter) for adapter in service.adapter_registry.list_infos()]}


@router.get(
    "/rules/adapters/{adapter_key}",
    dependencies=_read_dependencies(RPG_RULES_READ),
)
def get_adapter(adapter_key: str, service: RPGService = Depends(_service)) -> dict[str, Any]:
    """Return one supported RPG rules adapter."""

    try:
        return {"adapter": asdict(service.adapter_registry.get(adapter_key).info())}
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/campaigns",
    response_model=RPGCampaignResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=_write_dependencies(RPG_CAMPAIGNS_MANAGE),
)
def create_campaign(
    request: RPGCampaignCreateRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGCampaignResponse:
    """Create an RPG campaign."""

    try:
        campaign = service.create_campaign(
            request.title,
            request.description,
            request.default_adapter_key,
            idempotency_key=idempotency_key,
        )
        return RPGCampaignResponse.model_validate(asdict(campaign))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/campaigns/{campaign_id}/sessions",
    response_model=RPGSessionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def create_session(
    campaign_id: int,
    request: RPGSessionCreateRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGSessionResponse:
    """Create an RPG session under a campaign."""

    try:
        source = request.continue_from
        branch = request.branch_from
        session = service.create_session(
            branch_from=(branch.session_id, branch.expected_snapshot_version) if branch else None,
            continue_from=(source.session_id, source.expected_snapshot_version) if source else None,
            campaign_id=campaign_id,
            title=request.title,
            adapter_key=request.adapter_key,
            idempotency_key=idempotency_key,
        )
        return RPGSessionResponse.model_validate(asdict(session))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/events",
    response_model=RPGRecordEventsResponse,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def record_events(
    session_id: int,
    request: RPGRecordEventsRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGRecordEventsResponse:
    """Record user-authored RPG session events."""

    try:
        result = service.record_events(
            session_id=session_id,
            events=[event.model_dump() for event in request.events],
            source_type="user",
            expected_last_event_sequence=request.expected_last_event_sequence,
            idempotency_key=idempotency_key,
        )
        return RPGRecordEventsResponse(
            committed_events=[_event_payload(event) for event in result.committed_events],
            proposal=_proposal_payload(result.proposal),
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/rules/lookup",
    response_model=RPGRulesLookupResponse,
    dependencies=_read_dependencies(RPG_RULES_READ, MEDIA_READ),
)
async def lookup_rules(
    session_id: int,
    request: RPGRulesLookupRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(get_auth_principal),
    service: RPGService = Depends(_rules_service),
) -> RPGRulesLookupResponse:
    """Run scoped rules lookup or answer mode for an RPG session."""

    if request.mode == "answer":
        await _enforce_answer_mode_generation_controls(http_request, principal)
    try:
        return RPGRulesLookupResponse.model_validate(
            jsonable_encoder(
                asdict(
                    await service.lookup_rules(
                        session_id=session_id,
                        query=request.query,
                        mode=request.mode,
                        answer_options=RulesAnswerOptions(
                            provider=request.provider,
                            model=request.model,
                            temperature=request.temperature,
                            max_tokens=request.max_tokens,
                        ),
                    )
                )
            )
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/campaigns/{campaign_id}/rules-packs",
    response_model=RPGRulesPackRefsResponse,
    dependencies=_read_dependencies(RPG_CAMPAIGNS_READ, MEDIA_READ),
)
def list_campaign_rules_pack_refs(
    campaign_id: int,
    service: RPGService = Depends(_service),
) -> RPGRulesPackRefsResponse:
    """List campaign-level rules-pack references."""

    try:
        return _rules_pack_refs_response(service.list_campaign_rules_pack_refs(campaign_id))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.put(
    "/campaigns/{campaign_id}/rules-packs",
    response_model=RPGRulesPackRefsResponse,
    dependencies=_write_dependencies(RPG_CAMPAIGNS_MANAGE, MEDIA_READ),
)
async def replace_campaign_rules_pack_refs(
    campaign_id: int,
    request: RPGRulesPackRefsReplaceRequest,
    service: RPGService = Depends(_rules_service),
) -> RPGRulesPackRefsResponse:
    """Replace campaign-level rules-pack references."""

    try:
        result = await service.replace_campaign_rules_pack_refs(
            campaign_id=campaign_id,
            refs=[ref.model_dump() for ref in request.refs],
            expected_version=request.expected_version,
            idempotency_key=request.idempotency_key,
        )
        return _rules_pack_refs_response(result)
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions/{session_id}/rules-packs",
    response_model=RPGRulesPackRefsResponse,
    dependencies=_read_dependencies(RPG_SESSIONS_READ, MEDIA_READ),
)
def list_session_rules_pack_refs(
    session_id: int,
    service: RPGService = Depends(_service),
) -> RPGRulesPackRefsResponse:
    """List session-level rules-pack references."""

    try:
        return _rules_pack_refs_response(service.list_session_rules_pack_refs(session_id))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.put(
    "/sessions/{session_id}/rules-packs",
    response_model=RPGRulesPackRefsResponse,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE, MEDIA_READ),
)
async def replace_session_rules_pack_refs(
    session_id: int,
    request: RPGRulesPackRefsReplaceRequest,
    service: RPGService = Depends(_rules_service),
) -> RPGRulesPackRefsResponse:
    """Replace session-level rules-pack references."""

    try:
        result = await service.replace_session_rules_pack_refs(
            session_id=session_id,
            refs=[ref.model_dump() for ref in request.refs],
            expected_version=request.expected_version,
            idempotency_key=request.idempotency_key,
        )
        return _rules_pack_refs_response(result)
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/context",
    response_model=RPGContextResponse,
    dependencies=_read_dependencies(RPG_SESSIONS_READ, RPG_RULES_READ, MEDIA_READ),
)
async def build_context(
    session_id: int,
    request: RPGContextBuildRequest,
    service: RPGService = Depends(_rules_service),
) -> RPGContextResponse:
    """Build a bounded RPG session context bundle."""

    try:
        return RPGContextResponse.model_validate(
            jsonable_encoder(
                asdict(
                    await service.build_context(
                        session_id=session_id,
                        query=request.query,
                        max_chars=request.max_chars,
                    )
                )
            )
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/proposals/{proposal_id}/apply",
    response_model=RPGRecordEventsResponse,
    dependencies=_write_dependencies(RPG_PROPOSALS_REVIEW),
)
def apply_proposal(
    session_id: int,
    proposal_id: int,
    request: RPGProposalApplyRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGRecordEventsResponse:
    """Apply a pending model proposal after review."""

    try:
        result = service.apply_proposal(
            session_id=session_id,
            proposal_id=proposal_id,
            expected_last_event_sequence=request.expected_last_event_sequence,
            idempotency_key=idempotency_key,
            review_notes=request.review_notes,
        )
        return RPGRecordEventsResponse(
            committed_events=[_event_payload(event) for event in result.committed_events],
            proposal=None,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/proposals/{proposal_id}/reject",
    dependencies=_write_dependencies(RPG_PROPOSALS_REVIEW),
)
def reject_proposal(
    session_id: int,
    proposal_id: int,
    request: RPGProposalRejectRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> dict[str, Any]:
    """Reject a pending model proposal after review."""

    try:
        proposal = service.reject_proposal(
            session_id=session_id,
            proposal_id=proposal_id,
            idempotency_key=idempotency_key,
            review_notes=request.review_notes,
        )
        return {"proposal": _proposal_payload(proposal)}
    except Exception as exc:
        raise _map_error(exc) from exc


def _session_list_items(service: RPGService, sessions: list[Any]) -> list[RPGSessionListItem]:
    """Serialize session rows for list responses with their pending-proposal counts."""

    return [
        RPGSessionListItem.model_validate(
            {
                **asdict(session),
                "pending_proposal_count": service.repo.count_pending_proposals(
                    owner_user_id=service.owner_user_id,
                    session_id=session.id,
                ),
            }
        )
        for session in sessions
    ]


@router.get(
    "/campaigns",
    response_model=RPGCampaignListResponse,
    dependencies=_read_dependencies(RPG_CAMPAIGNS_READ),
)
def list_campaigns(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: RPGService = Depends(_service),
) -> RPGCampaignListResponse:
    """List the authenticated user's RPG campaigns."""

    try:
        campaigns, total = service.list_campaigns(status=status_filter, limit=limit, offset=offset)
        return RPGCampaignListResponse(
            items=[RPGCampaignListItem.model_validate(_campaign_fields(campaign)) for campaign in campaigns],
            total_count=total,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/campaigns/{campaign_id}",
    response_model=RPGCampaignDetail,
    dependencies=_read_dependencies(RPG_CAMPAIGNS_READ),
)
def get_campaign(
    campaign_id: int,
    service: RPGService = Depends(_service),
) -> RPGCampaignDetail:
    """Return one RPG campaign with its session count."""

    try:
        campaign, session_count = service.get_campaign_detail(campaign_id)
        return RPGCampaignDetail.model_validate({**_campaign_fields(campaign), "session_count": session_count})
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/campaigns/{campaign_id}/sessions",
    response_model=RPGSessionListResponse,
    dependencies=_read_dependencies(RPG_SESSIONS_READ),
)
def list_campaign_sessions(
    campaign_id: int,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: RPGService = Depends(_service),
) -> RPGSessionListResponse:
    """List the sessions belonging to one campaign."""

    try:
        sessions, total = service.list_sessions(
            campaign_id=campaign_id, status=status_filter, limit=limit, offset=offset
        )
        return RPGSessionListResponse(
            items=_session_list_items(service, sessions),
            total_count=total,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions",
    response_model=RPGSessionListResponse,
    dependencies=_read_dependencies(RPG_SESSIONS_READ),
)
def list_sessions(
    campaign_id: int | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: RPGService = Depends(_service),
) -> RPGSessionListResponse:
    """List the authenticated user's RPG sessions, optionally scoped to a campaign."""

    try:
        sessions, total = service.list_sessions(
            campaign_id=campaign_id, status=status_filter, limit=limit, offset=offset
        )
        return RPGSessionListResponse(
            items=_session_list_items(service, sessions),
            total_count=total,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions/{session_id}",
    response_model=RPGSessionDetail,
    dependencies=_read_dependencies(RPG_SESSIONS_READ),
)
def get_session(
    session_id: int,
    service: RPGService = Depends(_service),
) -> RPGSessionDetail:
    """Return one RPG session with authority settings and pending-proposal count."""

    try:
        session, pending_proposal_count = service.get_session_detail(session_id)
        return RPGSessionDetail.model_validate(
            {**asdict(session), "pending_proposal_count": pending_proposal_count,
             "custom_rules": service.get_snapshot(session_id, 0).snapshot.custom_rules}
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions/{session_id}/snapshot",
    response_model=RPGSnapshotResponse,
    dependencies=_read_dependencies(RPG_SESSIONS_READ),
)
def get_session_snapshot(
    session_id: int,
    version: int | None = Query(default=None, ge=0),
    service: RPGService = Depends(_service),
) -> RPGSnapshotResponse:
    """Return a session's snapshot state, optionally a historical version."""

    try:
        result = service.get_snapshot(session_id, snapshot_version=version)
        return RPGSnapshotResponse(
            snapshot_version=result.snapshot_version,
            last_event_sequence=result.last_event_sequence,
            snapshot=asdict(result.snapshot),
            diagnostics=result.diagnostics,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions/{session_id}/events",
    response_model=RPGEventsListResponse,
    dependencies=_read_dependencies(RPG_SESSIONS_READ),
)
def list_session_events(
    session_id: int,
    after_sequence: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    source_type: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
    service: RPGService = Depends(_service),
) -> RPGEventsListResponse:
    """List a session's event log with cursor pagination."""

    try:
        events = service.list_events(
            session_id,
            after_sequence=after_sequence,
            limit=limit,
            source_type=source_type,
            event_type=event_type,
        )
        next_after = events[-1].sequence_number if events else after_sequence
        return RPGEventsListResponse(
            items=[RPGEventResponse.model_validate(_event_payload(event)) for event in events],
            next_after_sequence=next_after,
            limit=limit,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions/{session_id}/proposals",
    response_model=RPGProposalListResponse,
    dependencies=_read_dependencies(RPG_PROPOSALS_REVIEW),
)
def list_session_proposals(
    session_id: int,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: RPGService = Depends(_service),
) -> RPGProposalListResponse:
    """List a session's model proposals for review."""

    try:
        proposals, total = service.list_proposals(
            session_id, status=status_filter, limit=limit, offset=offset
        )
        return RPGProposalListResponse(
            items=[jsonable_encoder(asdict(proposal)) for proposal in proposals],
            total_count=total,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.patch(
    "/campaigns/{campaign_id}",
    response_model=RPGCampaignDetail,
    dependencies=_write_dependencies(RPG_CAMPAIGNS_MANAGE),
)
def update_campaign(
    campaign_id: int,
    request: RPGCampaignUpdateRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGCampaignDetail:
    """Update campaign metadata or archive status."""

    try:
        service.update_campaign(
            campaign_id,
            title=request.title,
            description=request.description,
            change_rules="custom_rules" in request.model_fields_set,
            generation_config=request.generation_config,
            generation_request=request.generation_request,
            custom_rules=request.custom_rules.model_dump() if request.custom_rules else None,
            status=request.status,
            expected_version=request.expected_version,
            idempotency_key=idempotency_key,
        )
        detail, session_count = service.get_campaign_detail(campaign_id)
        return RPGCampaignDetail.model_validate({**_campaign_fields(detail), "session_count": session_count})
    except Exception as exc:
        raise _map_error(exc) from exc


@router.patch(
    "/sessions/{session_id}",
    response_model=RPGSessionDetail,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def update_session(
    session_id: int,
    request: RPGSessionUpdateRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGSessionDetail:
    """Update session metadata or archive status."""

    try:
        service.update_session(
            session_id,
            linked_chat_id=request.linked_chat_id,
            change_chat="linked_chat_id" in request.model_fields_set,
            title=request.title,
            status=request.status,
            expected_version=request.expected_version,
            idempotency_key=idempotency_key,
        )
        session, pending_proposal_count = service.get_session_detail(session_id)
        return RPGSessionDetail.model_validate(
            {**asdict(session), "pending_proposal_count": pending_proposal_count,
             "custom_rules": service.get_snapshot(session_id, 0).snapshot.custom_rules}
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.put(
    "/sessions/{session_id}/authority-settings",
    response_model=RPGSessionDetail,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def replace_authority_settings(
    session_id: int,
    request: RPGAuthoritySettingsReplaceRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGSessionDetail:
    """Replace a session's authority settings wholesale."""

    try:
        service.replace_authority_settings(
            session_id,
            authority_settings={
                "import_auto_commit": request.import_auto_commit,
                "mcp_auto_commit": request.mcp_auto_commit,
                "model_auto_commit": request.model_auto_commit,
                "model_auto_commit_event_types": request.model_auto_commit_event_types,
            },
            expected_version=request.expected_version,
            idempotency_key=idempotency_key,
        )
        session, pending_proposal_count = service.get_session_detail(session_id)
        return RPGSessionDetail.model_validate(
            {**asdict(session), "pending_proposal_count": pending_proposal_count,
             "custom_rules": service.get_snapshot(session_id, 0).snapshot.custom_rules}
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/snapshot/rebuild",
    response_model=RPGSnapshotRebuildResponse,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def rebuild_snapshot(
    session_id: int,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGSnapshotRebuildResponse:
    """Rebuild a session's snapshot by replaying its event log."""

    try:
        result = service.rebuild_snapshot(session_id, idempotency_key=idempotency_key)
        return RPGSnapshotRebuildResponse(
            snapshot_version=result.snapshot.snapshot_version,
            last_event_sequence=result.snapshot.last_event_sequence,
            event_count=result.event_count,
            replayed=result.replayed,
            diagnostics=result.snapshot.diagnostics_json,
        )
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/chat/proposals",
    response_model=RPGRecordEventsResponse,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE, "chat.conversations.messages"),
)
def propose_chat_events(
    session_id: int,
    request: RPGChatProposalRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
) -> RPGRecordEventsResponse:
    """Submit an explicit interpretation of a saved character reply for review."""
    try:
        result = service.record_events(
            session_id=session_id,
            events=[event.model_dump() for event in request.events],
            source_type="model",
            expected_last_event_sequence=request.expected_last_event_sequence,
            idempotency_key=idempotency_key,
            chat_reply=(request.chat_id, request.assistant_message_id),
        )
        return RPGRecordEventsResponse(committed_events=[], proposal=_proposal_payload(result.proposal))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post("/sessions/{session_id}/combat", dependencies=_write_dependencies(RPG_SESSIONS_MANAGE))
def resolve_combat(
    session_id: int,
    request: CombatAction,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=256),
    service: RPGService = Depends(_service),
) -> dict[str, Any]:
    """Resolve a GM-directed tactical action against the current turn."""
    try:
        return service.resolve_combat(session_id, request, idempotency_key)
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/rolls",
    response_model=RollResponse,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def resolve_rolls(
    session_id: int,
    request: RollRequest,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=256),
    service: RPGService = Depends(_service),
) -> RollResponse:
    """Resolve and persist session rolls with a durable retry receipt."""
    try:
        return RollResponse(**service.resolve_roll(session_id, request, "user", idempotency_key))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post(
    "/sessions/{session_id}/checks",
    response_model=RollResponse,
    dependencies=_write_dependencies(RPG_SESSIONS_MANAGE),
)
def resolve_checks(
    session_id: int,
    request: CheckRequest,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=256),
    service: RPGService = Depends(_service),
) -> RollResponse:
    """Resolve and persist session checks with a durable retry receipt."""
    try:
        return RollResponse(**service.resolve_roll(session_id, request, "user", idempotency_key))
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get(
    "/sessions/{session_id}/recap",
    response_model=RPGRecapDraft,
    dependencies=_read_dependencies(RPG_SESSIONS_READ),
)
def draft_recap(
    session_id: int, start: int = Query(ge=1), end: int = Query(ge=1),
    service: RPGService = Depends(_service),
) -> RPGRecapDraft:
    """Draft a recap without modifying the session."""
    try:
        return RPGRecapDraft(**service.draft_recap(session_id, start, end))
    except Exception as exc:
        raise _map_error(exc) from exc


async def _party_account(user_id: int) -> None:
    """Require an active local account before resolving an owner DB or granting access."""
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    if not 0 < user_id <= 2**63 - 1:
        raise HTTPException(404, "shared_session_unavailable")
    repo = await AuthnzUsersRepo.from_pool()
    user = await repo.get_user_by_id(user_id)
    if not user or not user.get("is_active") or user.get("security_locked_at"):
        raise HTTPException(404, "shared_session_unavailable")


async def _shared_party(owner_id: int, current_user: User = Depends(get_request_user)) -> PartyService:
    """Resolve an authenticated guest's target only on dedicated shared routes."""
    if owner_id == _owner_user_id(current_user):
        raise HTTPException(404, "shared_session_unavailable")
    await _party_account(owner_id)
    db = await get_chacha_db_for_owner(owner_id)
    repo = RPGRepository(db)
    if not await run_in_threadpool(repo._schema_present):
        raise HTTPException(404, "shared_session_unavailable")
    return PartyService(RPGService(repo=repo, owner_user_id=owner_id))


@router.get("/sessions/{session_id}/party", dependencies=_read_dependencies(RPG_CAMPAIGNS_READ, RPG_SESSIONS_READ))
def party_roster(session_id: int, service: RPGService = Depends(_service)) -> dict[str, Any]:
    """List this session's direct grants for the owner."""
    try:
        return PartyService(service).roster(session_id)
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post("/sessions/{session_id}/party", dependencies=_write_dependencies(RPG_CAMPAIGNS_MANAGE, RPG_SESSIONS_MANAGE))
async def grant_party(
    session_id: int, request: RPGPartyGrant, idempotency_key: str = Header(alias="Idempotency-Key", max_length=200),
    service: RPGService = Depends(_service),
) -> dict[str, Any]:
    """Grant character rights, invite a spectator or revoke an account."""
    if request.role != "revoke":
        await _party_account(request.user_id)
    try:
        roster: dict[str, Any] = await run_in_threadpool(
            PartyService(service).grant,
            session_id,
            request.user_id,
            request.role,
            request.actor_ids,
            request.expected_version,
            idempotency_key,
        )
        return roster
    except Exception as exc:
        raise _map_error(exc) from exc


@router.get("/shared/{owner_id}/sessions/{session_id}", dependencies=_read_dependencies(RPG_SESSIONS_READ))
def read_shared_party(
    session_id: int, party: PartyService = Depends(_shared_party), current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Return only the shared play fields for this authenticated participant."""
    try:
        return party.view(session_id, _owner_user_id(current_user))
    except Exception as exc:
        raise _map_error(exc, shared=True) from exc


@router.post("/shared/{owner_id}/sessions/{session_id}/actions", dependencies=_write_dependencies(RPG_SESSIONS_MANAGE))
def post_player_action(
    session_id: int, request: RPGPlayerAction, party: PartyService = Depends(_shared_party),
    current_user: User = Depends(get_request_user),
    idempotency_key: str = Header(alias="Idempotency-Key", max_length=200),
) -> dict[str, Any]:
    """Post a public action under the authenticated player's identity."""
    try:
        return party.action(session_id, _owner_user_id(current_user), request.actor_id, request.text,
                            request.expected_last_event_sequence, idempotency_key)
    except Exception as exc:
        raise _map_error(exc, shared=True) from exc


@router.post("/shared/{owner_id}/sessions/{session_id}/moves", dependencies=_write_dependencies(RPG_SESSIONS_MANAGE))
def move_player_token(
    session_id: int, request: RPGPlayerMove, party: PartyService = Depends(_shared_party),
    current_user: User = Depends(get_request_user),
    idempotency_key: str = Header(alias="Idempotency-Key", max_length=200),
) -> dict[str, Any]:
    """Move a visible token controlled by the authenticated player."""
    try:
        return party.move(session_id, _owner_user_id(current_user), request.board_id, request.actor_id,
                          request.x, request.y, request.expected_last_event_sequence, idempotency_key)
    except Exception as exc:
        raise _map_error(exc, shared=True) from exc


@router.get("/sessions/{session_id}/adventure/preview", dependencies=_read_dependencies(RPG_SESSIONS_READ, MEDIA_READ))
def preview_adventure(
    session_id: int,
    media_id: int = Query(gt=0),
    service: RPGService = Depends(_service),
    media_db: Any = Depends(get_media_db_for_user),
) -> dict[str, Any]:
    """Read an owned document without changing the selected session."""
    try:
        service.get_session_detail(session_id)
        return adventure.preview(media_db, service.owner_user_id, media_id)
    except Exception as exc:
        raise _map_error(exc) from exc


@router.post("/sessions/{session_id}/adventure", dependencies=_write_dependencies(RPG_SESSIONS_MANAGE, MEDIA_READ))
def publish_adventure(
    session_id: int,
    request: adventure.Review,
    idempotency_key: str = Header(alias="Idempotency-Key"),
    service: RPGService = Depends(_service),
    media_db: Any = Depends(get_media_db_for_user),
) -> RPGRecordEventsResponse:
    """Publish reviewed passages from the same source edition in one transaction."""
    try:
        result = service.publish_adventure(session_id, media_db, request, idempotency_key)
        return RPGRecordEventsResponse(
            committed_events=[_event_payload(e) for e in result.committed_events], proposal=None
        )
    except Exception as exc:
        raise _map_error(exc) from exc
