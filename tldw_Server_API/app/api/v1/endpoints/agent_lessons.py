"""REST endpoints for Agent Lessons to Notes and Managed Skill / Workspace Instruction promotion (X11-X12)."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.skills_deps import get_skills_service
from tldw_Server_API.app.core.Agent_Orchestration.agent_lessons_service import (
    AgentLessonError,
    AgentLessonsService,
)
from tldw_Server_API.app.core.Agent_Orchestration.db_factory import get_orchestration_db
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

router = APIRouter(prefix="/agent-lessons", tags=["agent-lessons"])


def _user_id_int(user: User) -> int:
    uid = getattr(user, "id_int", None)
    if uid is not None:
        return int(uid)
    try:
        return int(user.id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Numeric user ID required") from exc


def _resolve_caller_role(user: User, header_role: str | None) -> str:
    if header_role and header_role.strip().lower() == "subagent":
        return "subagent"
    roles = getattr(user, "roles", None) or []
    if any(str(r).strip().lower() == "subagent" for r in roles):
        return "subagent"
    return "owner"


class LessonProposalCreateRequest(BaseModel):
    actor_role: Literal["supervisor", "subagent", "user"] = "supervisor"
    target_note_id: str | None = None
    expected_note_version: int | None = Field(default=None, ge=1)
    title: str = Field(..., min_length=1, max_length=256)
    markdown: str = Field(..., min_length=1, max_length=65536)
    source_session_id: str | None = None
    source_attempt_id: str | None = None


class LessonProposalApplyRequest(BaseModel):
    expected_payload_sha256: str = Field(..., min_length=16, max_length=128)
    expected_note_version: int | None = Field(default=None, ge=1)


class LessonProposalPromoteRequest(BaseModel):
    destination: Literal["workspace_instructions", "managed_skill"]
    workspace_id: str | None = None
    instruction_file: str = Field(default="AGENTS.md", min_length=1, max_length=256)
    expected_root_id: str | None = None
    expected_file_sha256: str | None = None
    skill_name: str | None = None
    expected_skill_version: int | None = Field(default=None, ge=1)
    approve_trust: bool = False


@router.get("/proposals")
async def list_lesson_proposals(
    status: str | None = Query(default=None),
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = AgentLessonsService(user_id=uid, orchestration_db=get_orchestration_db(uid))
    items = await run_in_threadpool(lambda: svc.list_proposals(status=status))
    return {"proposals": items}


@router.post("/proposals", status_code=201)
async def create_lesson_proposal(
    body: LessonProposalCreateRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = AgentLessonsService(user_id=uid, orchestration_db=get_orchestration_db(uid))
    try:
        return await run_in_threadpool(
            lambda: svc.create_proposal(
                actor_role=body.actor_role,
                title=body.title,
                markdown=body.markdown,
                source_session_id=body.source_session_id,
                source_attempt_id=body.source_attempt_id,
                target_note_id=body.target_note_id,
                expected_note_version=body.expected_note_version,
            )
        )
    except AgentLessonError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/proposals/{proposal_id}/apply")
async def apply_lesson_proposal(
    proposal_id: str,
    body: LessonProposalApplyRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    actor_role_header: str | None = Header(default=None, alias="X-Agent-Actor-Role"),
    user: User = Depends(get_request_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = AgentLessonsService(user_id=uid, orchestration_db=get_orchestration_db(uid))
    caller_role = _resolve_caller_role(user, actor_role_header)
    try:
        return await run_in_threadpool(
            lambda: svc.apply_proposal(
                proposal_id=proposal_id,
                caller_role=caller_role,
                expected_payload_sha256=body.expected_payload_sha256,
                chacha_db=chacha_db,
                expected_note_version=body.expected_note_version,
                idempotency_key=idempotency_key,
            )
        )
    except AgentLessonError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/proposals/{proposal_id}/promote")
async def promote_lesson_proposal(
    proposal_id: str,
    body: LessonProposalPromoteRequest,
    actor_role_header: str | None = Header(default=None, alias="X-Agent-Actor-Role"),
    user: User = Depends(get_request_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    skills_service: SkillsService = Depends(get_skills_service),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = AgentLessonsService(user_id=uid, orchestration_db=get_orchestration_db(uid))
    caller_role = _resolve_caller_role(user, actor_role_header)
    actor_id = str(uid)
    try:
        return await svc.promote_proposal(
            proposal_id=proposal_id,
            caller_role=caller_role,
            destination=body.destination,
            chacha_db=chacha_db,
            workspace_id=body.workspace_id,
            instruction_file=body.instruction_file,
            expected_root_id=body.expected_root_id,
            expected_file_sha256=body.expected_file_sha256,
            skills_service=skills_service,
            skill_name=body.skill_name,
            expected_skill_version=body.expected_skill_version,
            approve_trust=body.approve_trust,
            actor_id=actor_id,
        )
    except AgentLessonError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
