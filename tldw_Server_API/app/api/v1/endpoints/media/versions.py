from __future__ import annotations

import contextlib
import json
from datetime import datetime
from typing import Any

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    status,
)
from loguru import logger

import tldw_Server_API.app.api.v1.utils.media_analysis as _media_analysis
import tldw_Server_API.app.core.DB_Management.media_db.api as _api
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    User,
    get_request_user,
    rbac_rate_limit,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.media_request_models import (
    AdvancedVersionUpsertRequest,
    MetadataPatchRequest,
    VersionCreateRequest,
    VersionRollbackRequest,
)
from tldw_Server_API.app.api.v1.schemas.media_response_models import (
    MediaDetailResponse,
    VersionDetailResponse,
)
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.media_analysis import media_source_sha256
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_DELETE, MEDIA_UPDATE
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_active_document_version_uuid,
    get_document_version,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    ConflictError,
    DatabaseError,
    InactiveMediaParentError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_versions_repository import (
    DocumentVersionsRepository,
)
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

router = APIRouter(tags=["Media Versioning"])

# Creating a version changes an existing item, just like updating content through PUT.
_VERSION_UPDATE_DEPENDENCIES = [
    Depends(RequirePermission(MEDIA_UPDATE)),
    Depends(rbac_rate_limit("media.update")),
]

_MEDIA_VERSIONS_COERCE_EXCEPTIONS = (
    AttributeError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)

_MEDIA_VERSIONS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    ImportError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)


def _normalized_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Validate public identifiers before mutating any version or index row."""
    try:
        return normalize_safe_metadata(metadata)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _apply_version_metadata(
    db: Any,
    media_id: int,
    body: MetadataPatchRequest | AdvancedVersionUpsertRequest,
    *,
    version_number: int | None = None,
) -> MediaDetailResponse:
    """Apply a metadata request and return the usual rich Media detail response."""
    advanced = body if isinstance(body, AdvancedVersionUpsertRequest) else None
    metadata = _normalized_metadata(body.safe_metadata) if body.safe_metadata is not None else None
    try:
        found = DocumentVersionsRepository.from_legacy_db(db).update_metadata(
            media_id,
            metadata,
            version_number=version_number,
            merge=body.merge,
            new_version=version_number is None and body.new_version,
            content=advanced.content if advanced is not None else None,
            prompt=advanced.prompt if advanced is not None else None,
            analysis_content=advanced.analysis_content if advanced is not None else None,
            null_if_empty=advanced is not None,
        )
    except InputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document version changed during update") from exc
    if not found:
        detail = "No active version found for this media." if version_number is None else "Version not found"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    details = _api.get_full_media_details_rich(
        db=db, media_id=media_id, include_content=True, include_versions=True, include_version_content=False
    )
    if not details:
        detail = "Media not found after version upsert" if advanced else "Media not found after metadata update"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
    return MediaDetailResponse(**details)


@router.get(
    "/{media_id:int}/versions",
    summary="List Media Versions",
    response_model=list[VersionDetailResponse],
    response_model_exclude_none=True,
)
async def list_versions(
    media_id: int = Path(..., description="The ID of the media item"),
    include_content: bool = Query(
        False,
        description="Include full content in response",
    ),
    limit: int = Query(
        10,
        ge=1,
        le=100,
        description="Results per page",
    ),
    page: int = Query(
        1,
        ge=1,
        description="Page number",
    ),
    db: Any = Depends(get_media_db_for_user),
) -> list[VersionDetailResponse]:
    """
    List active versions for an active media item.
    """
    logger.debug(
        "Listing versions for media_id: {} (Page: {}, Limit: {}, Content: {})",
        media_id,
        page,
        limit,
        include_content,
    )

    offset = (page - 1) * limit

    try:
        media_exists = _api.check_media_exists(db, media_id=media_id)
        if not media_exists:
            logger.warning(
                "Cannot list versions: Media ID {} not found or deleted.",
                media_id,
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Media item not found or deleted",
            )

        raw_rows = _api.list_document_versions(
            db,
            media_id,
            include_content=include_content,
            include_deleted=False,
            limit=limit,
            offset=offset,
        )

        versions: list[VersionDetailResponse] = []
        for rv in raw_rows:
            created_at_dt: datetime | None = rv.get("created_at")
            if isinstance(created_at_dt, str):
                with contextlib.suppress(*_MEDIA_VERSIONS_COERCE_EXCEPTIONS):
                    created_at_dt = datetime.fromisoformat(created_at_dt.replace("Z", "+00:00"))
            safe_md = rv.get("safe_metadata")
            if isinstance(safe_md, str):
                import json as _json

                try:
                    safe_md = _json.loads(safe_md)
                except _MEDIA_VERSIONS_COERCE_EXCEPTIONS:
                    safe_md = None
            versions.append(
                VersionDetailResponse(
                    uuid=rv.get("uuid"),
                    media_id=rv.get("media_id"),
                    version_number=rv.get("version_number"),
                    created_at=created_at_dt,
                    prompt=rv.get("prompt"),
                    analysis_content=rv.get("analysis_content"),
                    safe_metadata=safe_md,
                    content=rv.get("content") if include_content else None,
                )
            )

        return versions
    except DatabaseError as exc:
        logger.error(
            "Database error listing versions for media {}",
            media_id,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error occurred",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Unexpected error listing versions for media {}",
            media_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error listing versions",
        ) from exc


@router.get(
    "/{media_id:int}/versions/{version_number:int}",
    summary="Get Specific Media Version",
    response_model=VersionDetailResponse,
    response_model_exclude_none=True,
)
async def get_version(
    media_id: int = Path(..., description="The ID of the media item"),
    version_number: int = Path(..., description="The version number"),
    include_content: bool = Query(
        True,
        description="Include full content in response",
    ),
    db: Any = Depends(get_media_db_for_user),
) -> VersionDetailResponse:
    """
    Get details of a specific active version for an active media item.
    """
    logger.debug(
        "Getting version {} for media_id: {} (Content: {})",
        version_number,
        media_id,
        include_content,
    )
    try:
        version_dict = get_document_version(
            db,
            media_id=media_id,
            version_number=version_number,
            include_content=include_content,
        )

        if version_dict is None:
            logger.warning(
                "Active version {} not found for active media {}",
                version_number,
                media_id,
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Version not found or media/version is inactive",
            )

        created_at_dt = version_dict.get("created_at")
        if isinstance(created_at_dt, str):
            with contextlib.suppress(*_MEDIA_VERSIONS_COERCE_EXCEPTIONS):
                created_at_dt = datetime.fromisoformat(created_at_dt.replace("Z", "+00:00"))
        safe_md = version_dict.get("safe_metadata")
        if isinstance(safe_md, str):
            import json as _json

            try:
                safe_md = _json.loads(safe_md)
            except _MEDIA_VERSIONS_COERCE_EXCEPTIONS:
                safe_md = None

        return VersionDetailResponse(
            uuid=version_dict.get("uuid"),
            media_id=version_dict.get("media_id"),
            version_number=version_dict.get("version_number"),
            created_at=created_at_dt,
            prompt=version_dict.get("prompt"),
            analysis_content=version_dict.get("analysis_content"),
            safe_metadata=safe_md,
            content=version_dict.get("content") if include_content else None,
        )
    except ValueError as exc:
        logger.warning(
            "Invalid input for get_document_version: {}",
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request parameters",
        ) from exc
    except DatabaseError as exc:
        logger.error(
            "Database error getting version {} for media {}",
            version_number,
            media_id,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error occurred",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Unexpected error getting version {} for media {}",
            version_number,
            media_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error getting version",
        ) from exc


@router.post(
    "/{media_id:int}/versions",
    summary="Create Media Version",
    status_code=status.HTTP_201_CREATED,
    response_model=MediaDetailResponse,
    dependencies=_VERSION_UPDATE_DEPENDENCIES,
)
async def create_version(
    media_id: int,
    request_body: VersionCreateRequest,
    request: Request,
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> MediaDetailResponse:
    """
    Create a new document version for an active media item. Requires ``media.update``.
    """
    logger.debug("Attempting to create version for media_id: {}", media_id)

    # TEST_MODE diagnostics (best-effort; non-fatal if anything fails)
    try:
        if is_test_mode():
            db_path = getattr(db, "db_path_str", getattr(db, "db_path", "?"))
            headers: dict[str, Any] = getattr(request, "headers", {}) or {}
            logger.info(
                "TEST_MODE: create_version media_id={} db_path={} user_id={} "
                "auth_headers={{'X-API-KEY': {{'present': {}}}}, "
                "'Authorization': {{'present': {}}}}}",
                media_id,
                db_path,
                getattr(current_user, "id", "?"),
                bool(headers.get("X-API-KEY")),
                bool(headers.get("authorization")),
            )
    except _MEDIA_VERSIONS_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - diagnostics only
        pass

    try:
        import json as _json

        if request_body.content is not None and not _api.check_media_exists(db, media_id=media_id):
            logger.warning(
                "Cannot create version: Media ID {} not found or deleted.",
                media_id,
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Media not found or deleted",
            )

        normalized = _normalized_metadata(request_body.safe_metadata) if request_body.safe_metadata is not None else None
        with db.transaction():
            safe_metadata_json: str | None = None
            if normalized is not None:
                try:
                    safe_metadata_json = _json.dumps(
                        normalized,
                        ensure_ascii=False,
                    )
                except (TypeError, ValueError) as exc:
                    raise InputError("safe_metadata is not JSON-serializable") from exc

            content = request_body.content
            if content is None:
                content = _media_analysis.read_saved_media_text(db, media_id, owner_user_id=current_user.id, for_update=True)
                if media_source_sha256(content) != request_body.source_sha256:
                    raise HTTPException(409, detail={
                        "code": "media_analysis_source_changed",
                        "message": "This item changed during analysis. Run the analysis again.",
                    })
            result_dict = db.create_document_version(
                media_id=media_id,
                content=content,
                prompt=request_body.prompt,
                analysis_content=request_body.analysis_content,
                safe_metadata=safe_metadata_json,
            )

        logger.info(
            "Successfully created version {} (UUID: {}) for media_id: {}",
            result_dict.get("version_number"),
            result_dict.get("uuid"),
            media_id,
        )

        details = _api.get_full_media_details_rich(
            db=db,
            media_id=media_id,
            include_content=request_body.content is not None,
            include_versions=True,
            include_version_content=False,
        )
        if not details:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Media not found after version creation",
            )
        return MediaDetailResponse(**details)
    except InactiveMediaParentError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media not found or deleted") from exc
    except InputError as exc:
        logger.warning(
            "Cannot create version for media {}: {}",
            media_id,
            exc,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error occurred",
        ) from exc
    except (DatabaseError, ConflictError) as exc:
        logger.error(
            "Database error creating version for media {}",
            media_id,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error occurred",
            conflict_status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            conflict_detail="Database error occurred",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error(
            "Unexpected error creating version for media {}",
            media_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during version creation",
        ) from exc


@router.delete(
    "/{media_id:int}/versions/{version_number:int}",
    summary="Soft Delete Media Version",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[
        Depends(RequirePermission(MEDIA_DELETE)),
        Depends(rbac_rate_limit("media.delete")),
    ],
)
async def delete_version(
    media_id: int = Path(..., description="The ID of the media item"),
    version_number: int = Path(..., description="The version number"),
    db: Any = Depends(get_media_db_for_user),
) -> Response:
    """
    Soft delete a specific active version for an active media item. Requires ``media.delete``.
    """
    logger.debug(
        "Attempting to soft delete version {} for media_id: {}",
        version_number,
        media_id,
    )
    try:
        version_uuid = get_active_document_version_uuid(db, media_id, version_number)

        if not version_uuid:
            logger.warning(
                "Active version {} for active media {} not found.",
                version_number,
                media_id,
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Active media or specific active version not found.",
            )

        logger.debug(
            "Found UUID {} for version {} of media {}",
            version_uuid,
            version_number,
            media_id,
        )

        with db.transaction():
            success = db.soft_delete_document_version(version_uuid=version_uuid)

        if success:
            return Response(status_code=status.HTTP_204_NO_CONTENT)

        logger.warning(
            "Failed to delete version {} (UUID: {}) for media {} - likely the last active version.",
            version_number,
            version_uuid,
            media_id,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete the only active version of the document.",
        )
    except ConflictError as exc:
        logger.error(
            "Conflict deleting version {} (UUID: {}) for media {}: {}",
            version_number,
            locals().get("version_uuid"),
            media_id,
            exc,
            exc_info=True,
        )
        raise map_db_error_to_http(
            exc,
            conflict_detail="Conflict during deletion",
        ) from exc
    except InputError as exc:
        logger.error(
            "Input error deleting version {} for media {}: {}",
            version_number,
            media_id,
            exc,
            exc_info=True,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error occurred",
        ) from exc
    except DatabaseError as exc:
        logger.error(
            "Database error deleting version {} for media {}",
            version_number,
            media_id,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error occurred",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error(
            "Unexpected error deleting version {} for media {}",
            version_number,
            media_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error deleting version",
        ) from exc


@router.post(
    "/{media_id:int}/versions/rollback",
    summary="Rollback to Media Version",
    response_model=MediaDetailResponse,
    dependencies=_VERSION_UPDATE_DEPENDENCIES,
)
async def rollback_version(
    media_id: int,
    request_body: VersionRollbackRequest,
    db: Any = Depends(get_media_db_for_user),
) -> MediaDetailResponse:
    """
    Roll back an active media item to a specified previous version. Requires ``media.update``.
    """
    target_version_number = request_body.version_number
    logger.debug(
        "Attempting to rollback media_id {} to version {}",
        media_id,
        target_version_number,
    )
    try:
        with db.transaction():
            rollback_result = db.rollback_to_version(
                media_id=media_id,
                target_version_number=target_version_number,
            )

        if "error" in rollback_result:
            error_msg = rollback_result["error"]
            logger.warning(
                "Rollback failed for media {} to version {}: {}",
                media_id,
                target_version_number,
                error_msg,
            )
            lower_msg = error_msg.lower()
            if "not found" in lower_msg:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=error_msg,
                )
            if "cannot rollback to the current latest version" in error_msg:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=error_msg,
                )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_msg,
            )

        logger.info(
            "Rollback successful for media {} to version {}. New doc version: {}",
            media_id,
            target_version_number,
            rollback_result.get("new_document_version_number"),
        )
        details = _api.get_full_media_details_rich(
            db=db,
            media_id=media_id,
            include_content=True,
            include_versions=True,
            include_version_content=False,
        )
        if not details:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Media not found after rollback",
            )
        return MediaDetailResponse(**details)
    except InputError as exc:
        logger.warning(
            "Invalid DB input for rollback media {}: {}",
            media_id,
            exc,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error during rollback",
        ) from exc
    except ValueError as exc:
        logger.warning(
            "Invalid input for rollback media {}: {}",
            media_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request parameters",
        ) from exc
    except ConflictError as exc:
        logger.error(
            "Conflict rolling back media {} to version {}: {}",
            media_id,
            target_version_number,
            exc,
            exc_info=True,
        )
        raise map_db_error_to_http(
            exc,
            conflict_detail="Conflict during rollback",
        ) from exc
    except DatabaseError as exc:
        logger.error(
            "Database error rolling back media {} to version {}",
            media_id,
            target_version_number,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Database error during rollback",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error(
            "Unexpected error rolling back media {} to version {}",
            media_id,
            target_version_number,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during rollback",
        ) from exc


@router.patch(
    "/{media_id:int}/metadata",
    tags=["Media Management"],
    summary="Update safe metadata for the latest version",
    responses={409: {"description": "The selected document version changed during the update."}},
    response_model=MediaDetailResponse,
    dependencies=_VERSION_UPDATE_DEPENDENCIES,
)
async def patch_metadata(
    media_id: int = Path(..., description="The ID of the media item"),
    body: MetadataPatchRequest = Body(...),
    db: Any = Depends(get_media_db_for_user),
) -> MediaDetailResponse:
    """
    Update safe_metadata on the latest active version or create a new version. Requires ``media.update``.
    """
    try:
        return _apply_version_metadata(db, media_id, body)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error(
            "Error patching safe metadata for media {}",
            media_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update metadata",
        ) from exc


@router.put(
    "/{media_id:int}/versions/{version_number:int}/metadata",
    summary="Set safe metadata for a specific version",
    responses={409: {"description": "The selected document version changed during the update."}},
    response_model=MediaDetailResponse,
    dependencies=_VERSION_UPDATE_DEPENDENCIES,
)
async def put_version_metadata(
    media_id: int = Path(..., description="The ID of the media item"),
    version_number: int = Path(..., description="The version number"),
    body: MetadataPatchRequest = Body(...),
    db: Any = Depends(get_media_db_for_user),
) -> MediaDetailResponse:
    """
    Set or merge safe_metadata JSON on a specific active version. Requires ``media.update``.
    """
    try:
        return _apply_version_metadata(db, media_id, body, version_number=version_number)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error(
            "Error updating metadata for media {} v{}",
            media_id,
            version_number,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update version metadata",
        ) from exc


@router.post(
    "/{media_id:int}/versions/advanced",
    summary="Create or update version with content + safe metadata",
    responses={409: {"description": "The selected document version changed during the update."}},
    response_model=MediaDetailResponse,
    dependencies=_VERSION_UPDATE_DEPENDENCIES,
)
async def create_or_update_version_advanced(
    media_id: int,
    body: AdvancedVersionUpsertRequest,
    db: Any = Depends(get_media_db_for_user),
) -> MediaDetailResponse:
    """
    Convenience endpoint to create a new version or update latest metadata. Requires ``media.update``.
    """
    try:
        return _apply_version_metadata(db, media_id, body)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error(
            "Error in advanced version upsert for media {}: {}",
            media_id,
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upsert version",
        ) from exc


__all__ = ["router"]
