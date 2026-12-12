# app/api/v1/endpoints/skills.py
#
# REST API endpoints for skills management
#
"""
Skills API Endpoints
====================

Provides CRUD operations for SKILL.md-based skills:
- List, get, create, update, delete skills
- Import/export skills as files
- Execute skills with argument substitution
"""

import asyncio
import re
from pathlib import Path
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import Response
from loguru import logger

import tldw_Server_API.app.core.Skills.skills_service as _skills_service
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import CurrentPrincipal, check_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

# Local Imports
from tldw_Server_API.app.api.v1.schemas.skills_schemas import (
    SkillBulkDeleteRequest,
    SkillBulkDeleteResponse,
    SkillContext,
    SkillContextPayload,
    SkillCreate,
    SkillExecuteRequest,
    SkillExecutionResult,
    SkillImportPreviewRequest,
    SkillImportPreviewResponse,
    SkillImportRequest,
    SkillListOrder,
    SkillListSort,
    SkillResponse,
    SkillsListResponse,
    SkillSummary,
    SkillTrashItem,
    SkillTrashListResponse,
    SkillUpdate,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityBlocked
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.skill_bundle_format import MAX_SKILL_UPLOAD_BYTES
from tldw_Server_API.app.core.Skills.bundle_import import decode_markdown
from tldw_Server_API.app.core.Skills.exceptions import (
    SkillConflictError,
    SkillNotFoundError,
    SkillsError,
    SkillToolBudgetExceeded,
    SkillValidationError,
)
from tldw_Server_API.app.core.Skills.runtime_metadata import build_skill_runtime_metadata
from tldw_Server_API.app.core.Skills.skill_executor import RequestContext, SkillExecutor
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

router = APIRouter(dependencies=[Depends(check_rate_limit)])

MAX_SKILL_IMPORT_PREVIEW_UPLOAD_BYTES = MAX_SKILL_UPLOAD_BYTES
_ZIP_UPLOAD_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
CONTEXT_INTEGRITY_LOCKED_DETAIL = "Asset is quarantined pending admin review."
_SKILLS_SERVICE_ATTRIBUTE = "_tldw_skills_service"
_MAX_SKILL_VERSION = 9_223_372_036_854_775_807


async def _read_skill_import_upload(file: UploadFile) -> bytes:
    """Read a skill import upload with a hard size cap."""
    content = await file.read(MAX_SKILL_UPLOAD_BYTES + 1)
    if len(content) > MAX_SKILL_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                "Skill import file exceeds "
                f"{MAX_SKILL_UPLOAD_BYTES // (1024 * 1024)}MB limit"
            ),
        )
    return content


def _is_zip_upload(content: bytes) -> bool:
    """Detect zip archives from trusted file bytes instead of upload metadata."""
    return any(content.startswith(signature) for signature in _ZIP_UPLOAD_SIGNATURES)


def _decode_skill_upload(content: bytes, filename: str | None) -> tuple[str, str | None]:
    """Apply the same Markdown limits and name inference to both file routes."""
    name = Path(filename).stem.lower() if filename else None
    return decode_markdown(content), None if name == "skill" else name


def _upload_log_name(filename: str | None) -> str:
    """Return a bounded basename for structured upload logs."""
    raw_name = str(filename or "unnamed")
    return raw_name.replace("\\", "/").rsplit("/", 1)[-1][:128]


async def get_skills_service(
    principal: CurrentPrincipal,
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> SkillsService:
    """
    FastAPI dependency to get the SkillsService instance for the identified user.
    """
    if not isinstance(principal.user_id, int):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User identification failed for Skills service.",
        )

    user_id = principal.user_id
    user_base_dir = await asyncio.to_thread(DatabasePaths.get_user_base_directory, user_id)

    return await asyncio.to_thread(_get_cached_skills_service, user_id, user_base_dir, chacha_db)


def _get_cached_skills_service(
    user_id: int,
    base_path: Path,
    db: CharactersRAGDB,
) -> SkillsService:
    """Reuse service state without extending the owning database's lifetime."""
    cached = getattr(db, _SKILLS_SERVICE_ATTRIBUTE, None)
    if (
        isinstance(cached, _skills_service.SkillsService)
        and cached.user_id == user_id
        and cached.base_path == Path(base_path)
    ):
        return cached
    service = _skills_service.SkillsService(user_id=user_id, base_path=base_path, db=db)
    setattr(db, _SKILLS_SERVICE_ATTRIBUTE, service)
    return service


def _parse_if_match_version(value: str | None) -> int | None:
    """Parse a plain numeric version or a standard quoted numeric entity tag."""
    if value is None:
        return None
    match = re.fullmatch(r'(?:"([0-9]{1,19})"|([0-9]{1,19}))', value.strip())
    if match is not None:
        version = int(match.group(1) or match.group(2))
        if version <= _MAX_SKILL_VERSION:
            return version
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="If-Match must be a numeric skill version",
    )


def _skill_data_to_response(skill_data: dict) -> SkillResponse:
    """Convert skill data dict to SkillResponse."""
    allowed_tools = skill_data.get("allowed_tools")
    model = skill_data.get("model")
    context = skill_data.get("context") or "inline"
    disable_model_invocation = bool(skill_data.get("disable_model_invocation"))
    return SkillResponse(
        id=skill_data["id"],
        name=skill_data["name"],
        description=skill_data.get("description"),
        argument_hint=skill_data.get("argument_hint"),
        disable_model_invocation=disable_model_invocation,
        user_invocable=skill_data.get("user_invocable", True),
        allowed_tools=allowed_tools,
        model=model,
        context=context,
        raw_content=skill_data.get("raw_content") or skill_data["content"],
        runtime=build_skill_runtime_metadata(
            context=context,
            allowed_tools=allowed_tools,
            model=model,
            disable_model_invocation=disable_model_invocation,
        ),
        content=skill_data["content"],
        supporting_files=skill_data.get("supporting_files"),
        directory_path=skill_data["directory_path"],
        created_at=skill_data["created_at"],
        last_modified=skill_data["last_modified"],
        version=skill_data["version"],
    )


def _metadata_to_summary(metadata) -> SkillSummary:
    """Convert SkillMetadata to SkillSummary."""
    allowed_tools = getattr(metadata, "allowed_tools", None)
    model = getattr(metadata, "model", None)
    context = getattr(metadata, "context", None) or "inline"
    disable_model_invocation = bool(getattr(metadata, "disable_model_invocation", False))
    return SkillSummary(
        name=metadata.name,
        description=metadata.description,
        argument_hint=metadata.argument_hint,
        user_invocable=metadata.user_invocable,
        disable_model_invocation=disable_model_invocation,
        allowed_tools=allowed_tools,
        model=model,
        context=context,
        runtime=build_skill_runtime_metadata(
            context=context,
            allowed_tools=allowed_tools,
            model=model,
            disable_model_invocation=disable_model_invocation,
        ),
        version=metadata.version or 1,
    )


def _trash_data_to_response(skill_data: dict) -> SkillTrashItem:
    """Convert deleted service metadata to a typed Trash item."""
    context = skill_data.get("context") or "inline"
    allowed_tools = skill_data.get("allowed_tools")
    model = skill_data.get("model")
    disable_model_invocation = bool(skill_data.get("disable_model_invocation"))
    return SkillTrashItem(
        name=skill_data["name"],
        description=skill_data.get("description"),
        argument_hint=skill_data.get("argument_hint"),
        user_invocable=skill_data.get("user_invocable", True),
        disable_model_invocation=disable_model_invocation,
        allowed_tools=allowed_tools,
        model=model,
        context=context,
        runtime=build_skill_runtime_metadata(
            context=context,
            allowed_tools=allowed_tools,
            model=model,
            disable_model_invocation=disable_model_invocation,
        ),
        version=skill_data["version"],
        deleted_at=skill_data["deleted_at"],
        restorable=skill_data["restorable"],
        restore_unavailable_reason=skill_data.get("restore_unavailable_reason"),
    )


def _raise_context_integrity_locked(exc: ContextIntegrityBlocked) -> None:
    raise HTTPException(
        status_code=status.HTTP_423_LOCKED,
        detail=CONTEXT_INTEGRITY_LOCKED_DETAIL,
    ) from exc


@router.get("/", response_model=SkillsListResponse)
async def list_skills(
    include_hidden: bool = Query(False, description="Include hidden skills (user_invocable=false)"),
    q: Optional[str] = Query(
        None,
        max_length=200,
        description="Case-insensitive search across skill names, descriptions, and argument hints",
    ),
    context: SkillContext | None = Query(
        None,
        description="Filter by execution context",
    ),
    user_invocable: bool | None = Query(
        None,
        description="Filter by visibility; overrides include_hidden when provided",
    ),
    has_tools: bool | None = Query(
        None,
        description="Filter by whether a skill declares allowed tools",
    ),
    model: Optional[str] = Query(
        None,
        max_length=200,
        description="Filter by exact model override",
    ),
    sort: SkillListSort = Query(
        "name",
        description="Sort field",
    ),
    order: SkillListOrder = Query(
        "asc",
        description="Sort direction",
    ),
    limit: int = Query(100, ge=1, le=500, description="Maximum number of skills to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    service: SkillsService = Depends(get_skills_service),
) -> SkillsListResponse:
    """
    List available skills.

    Returns skill summaries (descriptions only, not full content).
    """
    try:
        skills = await service.list_skills(
            include_hidden=include_hidden,
            q=q,
            context=context,
            user_invocable=user_invocable,
            has_tools=has_tools,
            model=model,
            sort=sort,
            order=order,
            limit=limit,
            offset=offset,
        )
        total = await service.get_total_count(
            include_hidden=include_hidden,
            q=q,
            context=context,
            user_invocable=user_invocable,
            has_tools=has_tools,
            model=model,
        )

        return SkillsListResponse(
            skills=[_metadata_to_summary(s) for s in skills],
            count=len(skills),
            total=total,
            limit=limit,
            offset=offset,
            pagination=build_offset_pagination_meta(
                limit=limit,
                offset=offset,
                total=total,
                count=len(skills),
            ),
        )
    except SkillsError as e:
        logger.error("Error listing skills")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list skills",
        ) from e


@router.get("/context", response_model=SkillContextPayload)
async def get_skills_context(
    service: SkillsService = Depends(get_skills_service),
):
    """
    Get skill context payload for LLM injection.

    Returns formatted skill descriptions suitable for including in chat context.
    """
    try:
        payload = await service.get_context_payload_async()
        return SkillContextPayload(
            available_skills=[SkillSummary(**s) for s in payload["available_skills"]],
            context_text=payload["context_text"],
        )
    except SkillsError as e:
        logger.error("Error getting skills context")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get skills context",
        ) from e


@router.post("/bulk-delete", response_model=SkillBulkDeleteResponse)
async def bulk_delete_skills(
    request: SkillBulkDeleteRequest,
    service: SkillsService = Depends(get_skills_service),
) -> SkillBulkDeleteResponse:
    """
    Delete multiple selected skills.

    Validates every supplied version before deleting any selected skill.
    """
    try:
        deleted = await service.bulk_delete_skills(
            [item.model_dump() for item in request.skills]
        )
        return SkillBulkDeleteResponse(deleted=deleted, count=len(deleted))
    except SkillNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        ) from e
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error(
            "Error bulk deleting skills user_id={} selected_count={} error_type={}",
            service.user_id,
            len(request.skills),
            type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to bulk delete skills",
        ) from e


@router.get("/trash", response_model=SkillTrashListResponse)
async def list_skill_trash(
    limit: int = Query(100, ge=1, le=500, description="Maximum deleted skills to return"),
    offset: int = Query(0, ge=0, description="Offset for Trash pagination"),
    service: SkillsService = Depends(get_skills_service),
) -> SkillTrashListResponse:
    """List deleted skills and whether each archived bundle is restorable."""
    try:
        skills = await service.list_trash(limit=limit, offset=offset)
        total = await service.get_trash_count()
        return SkillTrashListResponse(
            skills=[_trash_data_to_response(skill) for skill in skills],
            count=len(skills),
            total=total,
            limit=limit,
            offset=offset,
            pagination=build_offset_pagination_meta(
                limit=limit,
                offset=offset,
                total=total,
                count=len(skills),
            ),
        )
    except SkillsError as e:
        logger.error(
            "Error listing Skills Trash user_id={} limit={} offset={} error_type={}",
            service.user_id,
            limit,
            offset,
            type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list Skills Trash",
        ) from e


@router.post("/{skill_name}/restore", response_model=SkillResponse)
async def restore_skill(
    skill_name: str,
    if_match: Optional[str] = Header(None, alias="If-Match"),
    service: SkillsService = Depends(get_skills_service),
) -> SkillResponse:
    """Restore a complete skill bundle from Trash."""
    expected_version = _parse_if_match_version(if_match)
    try:
        skill_data = await service.restore_skill(
            skill_name,
            expected_version=expected_version,
        )
        return _skill_data_to_response(skill_data)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found in Trash",
        ) from None
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error(
            "Error restoring skill from Trash user_id={} skill_name={} "
            "expected_version={} error_type={}",
            service.user_id,
            skill_name,
            expected_version,
            type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to restore skill",
        ) from e


@router.delete("/{skill_name}/purge", status_code=status.HTTP_204_NO_CONTENT)
async def purge_skill(
    skill_name: str,
    if_match: Optional[str] = Header(None, alias="If-Match"),
    service: SkillsService = Depends(get_skills_service),
) -> None:
    """Permanently delete a skill already in Trash."""
    expected_version = _parse_if_match_version(if_match)
    try:
        await service.purge_skill(skill_name, expected_version=expected_version)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found in Trash",
        ) from None
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error(
            "Error permanently deleting skill from Trash user_id={} skill_name={} "
            "expected_version={} error_type={}",
            service.user_id,
            skill_name,
            expected_version,
            type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to permanently delete skill",
        ) from e


@router.get("/{skill_name}", response_model=SkillResponse)
async def get_skill(
    skill_name: str,
    service: SkillsService = Depends(get_skills_service),
):
    """
    Get full skill content by name.

    Returns complete skill data including SKILL.md content and supporting files.
    """
    try:
        skill_data = await service.get_skill(skill_name)
        return _skill_data_to_response(skill_data)
    except ContextIntegrityBlocked as e:
        _raise_context_integrity_locked(e)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found",
        ) from None
    except SkillValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except SkillsError as e:
        logger.error("Error getting skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get skill",
        ) from e


@router.post("/", response_model=SkillResponse, status_code=status.HTTP_201_CREATED)
async def create_skill(
    skill: SkillCreate,
    service: SkillsService = Depends(get_skills_service),
):
    """
    Create a new skill.

    The content should be full SKILL.md content with optional YAML frontmatter.
    """
    try:
        skill_data = await service.create_skill(
            name=skill.name,
            content=skill.content,
            supporting_files=skill.supporting_files,
        )
        return _skill_data_to_response(skill_data)
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error("Error creating skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create skill",
        ) from e


@router.put("/{skill_name}", response_model=SkillResponse)
async def update_skill(
    skill_name: str,
    skill: SkillUpdate,
    if_match: Optional[str] = Header(None, alias="If-Match"),
    service: SkillsService = Depends(get_skills_service),
) -> SkillResponse:
    """
    Update an existing skill.

    Supports optimistic locking via a plain or quoted numeric If-Match version.
    """
    expected_version = _parse_if_match_version(if_match)
    try:
        skill_data = await service.update_skill(
            name=skill_name,
            content=skill.content,
            supporting_files=skill.supporting_files,
            expected_version=expected_version,
        )
        return _skill_data_to_response(skill_data)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found",
        ) from None
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error("Error updating skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update skill",
        ) from e


@router.delete("/{skill_name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_skill(
    skill_name: str,
    if_match: Optional[str] = Header(None, alias="If-Match"),
    service: SkillsService = Depends(get_skills_service),
) -> None:
    """
    Delete a skill.

    Supports optimistic locking via a plain or quoted numeric If-Match version.
    """
    expected_version = _parse_if_match_version(if_match)
    try:
        await service.delete_skill(skill_name, expected_version=expected_version)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found",
        ) from None
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error("Error deleting skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete skill",
        ) from e


@router.post("/import/preview", response_model=SkillImportPreviewResponse)
async def preview_import_skill(
    request: SkillImportPreviewRequest,
    service: SkillsService = Depends(get_skills_service),
):
    """
    Preview a skill import from SKILL.md content without mutating stored skills.
    """
    try:
        preview = await service.preview_import_skill(
            content=request.content,
            name=request.name,
            supporting_files=request.supporting_files,
        )
        return SkillImportPreviewResponse.model_validate(preview)
    except SkillsError as e:
        logger.bind(
            action="preview_import_skill",
            skill_name=request.name or "",
        ).exception("Error previewing skill import")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to preview skill import",
        ) from e


@router.post("/import", response_model=SkillResponse, status_code=status.HTTP_201_CREATED)
async def import_skill(
    request: SkillImportRequest,
    service: SkillsService = Depends(get_skills_service),
):
    """
    Import a skill from SKILL.md content.

    Set overwrite=true to replace an existing skill with the same name.
    """
    try:
        skill_data = await service.import_skill(
            content=request.content,
            name=request.name,
            supporting_files=request.supporting_files,
            overwrite=request.overwrite,
            expected_version=request.expected_version,
        )
        return _skill_data_to_response(skill_data)
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error("Error importing skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to import skill",
        ) from e


@router.post("/import/file/preview", response_model=SkillImportPreviewResponse)
async def preview_import_skill_from_file(
    file: UploadFile = File(..., description="SKILL.md file or zip archive"),
    service: SkillsService = Depends(get_skills_service),
):
    """
    Preview a skill import from an uploaded file without mutating stored skills.

    Accepts either a SKILL.md file or a zip archive containing a skill directory.
    """
    filename = _upload_log_name(file.filename)
    try:
        content = await _read_skill_import_upload(file)

        if _is_zip_upload(content):
            preview = await service.preview_import_from_zip(content)
            return SkillImportPreviewResponse.model_validate(preview)

        text_content, name = await asyncio.to_thread(_decode_skill_upload, content, file.filename)
        preview = await service.preview_import_skill(
            content=text_content,
            name=name,
        )
        return SkillImportPreviewResponse.model_validate(preview)
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.bind(
            action="preview_import_skill_file",
            filename=filename,
        ).exception("Error previewing skill import from file")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to preview skill import from file",
        ) from e


@router.post("/import/file", response_model=SkillResponse, status_code=status.HTTP_201_CREATED)
async def import_skill_from_file(
    file: UploadFile = File(..., description="SKILL.md file or zip archive"),
    overwrite: bool = Query(False, description="Overwrite existing skill"),
    expected_version: Optional[int] = Query(
        None,
        ge=1,
        description="Existing version confirmed by import preview",
    ),
    service: SkillsService = Depends(get_skills_service),
):
    """
    Import a skill from an uploaded file.

    Accepts either a SKILL.md file or a zip archive containing a skill directory.
    """
    try:
        content = await _read_skill_import_upload(file)

        if _is_zip_upload(content):
            # Import from zip
            skill_data = await service.import_from_zip(
                content,
                overwrite=overwrite,
                expected_version=expected_version,
            )
        else:
            text_content, name = await asyncio.to_thread(_decode_skill_upload, content, file.filename)
            skill_data = await service.import_skill(
                content=text_content,
                name=name,
                overwrite=overwrite,
                expected_version=expected_version,
            )

        return _skill_data_to_response(skill_data)
    except SkillConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    except SkillValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except SkillsError as e:
        logger.error("Error importing skill from file")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to import skill from file",
        ) from e


@router.get(
    "/{skill_name}/export",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Skill zip archive",
            "content": {
                "application/zip": {
                    "schema": {"type": "string", "format": "binary"},
                },
            },
        },
    },
)
async def export_skill(
    skill_name: str,
    service: SkillsService = Depends(get_skills_service),
):
    """
    Export a skill as a downloadable zip file.

    The zip contains the skill directory with SKILL.md and any supporting files.
    """
    try:
        zip_data = await service.export_skill(skill_name)
        return Response(
            content=zip_data,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{skill_name}.zip"',
            },
        )
    except ContextIntegrityBlocked as e:
        _raise_context_integrity_locked(e)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found",
        ) from None
    except SkillValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except SkillsError as e:
        logger.error("Error exporting skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to export skill",
        ) from e


@router.post("/{skill_name}/execute", response_model=SkillExecutionResult)
async def execute_skill(
    skill_name: str,
    request: SkillExecuteRequest,
    principal: CurrentPrincipal,
    service: SkillsService = Depends(get_skills_service),
):
    """
    Execute a skill with optional arguments.

    Returns the rendered prompt with argument substitution applied.
    This endpoint is useful for testing/previewing skill output.
    """
    try:
        skill_data = await service.get_skill(skill_name)

        executor = SkillExecutor()
        ctx = None
        if isinstance(principal.user_id, int):
            # Populate full RequestContext for fork mode support
            try:
                from tldw_Server_API.app.core.config_llm_providers import get_default_provider

                default_provider = get_default_provider()
            except Exception:
                default_provider = "openai"
            try:
                from tldw_Server_API.app.core.config import load_and_log_configs

                app_config = load_and_log_configs()
            except Exception:
                app_config = None
            ctx = RequestContext(
                user_id=principal.user_id,
                default_provider=default_provider,
                app_config=app_config,
                client_id=getattr(service.db, "client_id", None) if getattr(service, "db", None) else None,
            )
        result = await executor.execute(
            skill_data=skill_data,
            arguments=request.args or "",
            context=ctx,
            dry_run=request.dry_run,
        )

        return SkillExecutionResult(
            skill_name=result.skill_name,
            rendered_prompt=result.rendered_prompt,
            allowed_tools=result.allowed_tools,
            model_override=result.model_override,
            execution_mode=result.execution_mode,
            fork_output=result.fork_output,
            dry_run=result.dry_run,
        )
    except ContextIntegrityBlocked as e:
        _raise_context_integrity_locked(e)
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found",
        ) from None
    except SkillToolBudgetExceeded as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.code) from exc
    except SkillsError as e:
        logger.error("Error executing skill")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to execute skill",
        ) from e


@router.post(
    "/seed",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    summary="Seed built-in example skills",
    description="Copy built-in example skills into the user's skills directory.",
)
async def seed_builtin_skills(
    overwrite: bool = False,
    service: SkillsService = Depends(get_skills_service),
):
    """Seed built-in example skills.

    Args:
        overwrite: If true, replace existing skills with same names.
    """
    seeded = await service.seed_builtin_skills(overwrite=overwrite)
    return {"seeded": seeded, "count": len(seeded)}


from pydantic import BaseModel as _BaseModel, Field as _Field


class SkillTrustApprovalRequest(_BaseModel):
    expected_version: int = _Field(..., ge=1)
    expected_content_sha256: str = _Field(..., min_length=16, max_length=128)


@router.post(
    "/{skill_name}/trust",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    summary="Explicitly approve owner trust for a managed skill version and digest",
)
async def approve_skill_trust(
    skill_name: str,
    request: SkillTrustApprovalRequest,
    principal: CurrentPrincipal,
    service: SkillsService = Depends(get_skills_service),
) -> dict:
    """Bind explicit owner trust to a skill's exact version and content_sha256."""
    try:
        return await service.approve_skill_trust(
            skill_name,
            expected_version=request.expected_version,
            expected_content_sha256=request.expected_content_sha256,
            actor_id=str(getattr(principal, "user_id", "") or ""),
        )
    except SkillNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill '{skill_name}' not found",
        ) from None
    except SkillConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "skill_trust_digest_conflict", "message": str(exc)},
        ) from exc
    except SkillValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


#
# End of skills.py
#######################################################################################################################
