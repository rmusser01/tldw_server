import asyncio
import json
from collections.abc import Mapping
from math import ceil
from typing import Annotated, Any, Optional

from fastapi import (
    APIRouter,
    Body,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from loguru import logger
from starlette.concurrency import run_in_threadpool

import tldw_Server_API.app.api.v1.utils.cache as _cache
import tldw_Server_API.app.core.DB_Management.media_db.api as _api
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequirePermission, User, get_request_user, rbac_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import (
    get_media_db_for_user,
    try_get_media_db_for_user,
)
from tldw_Server_API.app.api.v1.schemas.media_request_models import SearchRequest
from tldw_Server_API.app.api.v1.schemas.media_response_models import (
    MediaListItem,
    MediaListResponse,
    PaginationInfo,
)
from tldw_Server_API.app.api.v1.utils.cache import is_not_modified
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.pagination import build_page_pagination_meta
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_DELETE
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    count_trashed_media,
    list_trashed_media_ids,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    DatabaseError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

from .....core.DB_Management.media_db.legacy_maintenance import (
    permanently_delete_item,
)

router = APIRouter(tags=["Media Management"])
_NOT_MODIFIED_OPENAPI_RESPONSE = {
    status.HTTP_304_NOT_MODIFIED: {
        "description": "Media listing not modified (ETag match).",
    },
}

_MEDIA_LISTING_COERCE_EXCEPTIONS = (
    AttributeError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)

_MEDIA_LISTING_NONCRITICAL_EXCEPTIONS = (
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


try:
    HTTP_422_UNPROCESSABLE = status.HTTP_422_UNPROCESSABLE_CONTENT
except AttributeError:  # Starlette < 0.27
    HTTP_422_UNPROCESSABLE = status.HTTP_422_UNPROCESSABLE_ENTITY


_SEARCH_RATE_LIMIT = "600/minute" if is_test_mode() else "30/minute"

_EMAIL_MEDIA_SEARCH_DELEGATION_MODES = {"opt_in", "auto_email"}


def _normalize_media_types(media_types: list[str] | None) -> list[str]:
    return [str(media_type).strip().lower() for media_type in (media_types or []) if str(media_type).strip()]


def _parse_csv_values(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [value.strip() for value in str(raw_value).split(",") if value.strip()]


def _as_optional_str(raw_value: Any) -> str | None:
    """Return a stripped string value for whitelisted source-picker fields."""
    if raw_value is None:
        return None
    value = str(raw_value).strip()
    return value or None


def _as_optional_bool(raw_value: Any) -> bool | None:
    """Coerce common stored boolean encodings without exposing unknown values."""
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, int):
        return bool(raw_value)
    if isinstance(raw_value, str):
        value = raw_value.strip().lower()
        if value in {"1", "true", "yes", "y"}:
            return True
        if value in {"0", "false", "no", "n"}:
            return False
    return None


def _as_metadata_mapping(raw_value: Any) -> dict[str, Any]:
    """Parse safe_metadata into a mapping for field-by-field allowlisting."""
    if isinstance(raw_value, Mapping):
        return dict(raw_value)
    if not isinstance(raw_value, str) or not raw_value.strip():
        return {}
    try:
        parsed = json.loads(raw_value)
    except (TypeError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _first_present(record: Mapping[str, Any], metadata: Mapping[str, Any], *keys: str) -> Any:
    """Find the first non-empty value across row fields and safe metadata."""
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
        value = metadata.get(key)
        if value not in (None, ""):
            return value
    return None


def _workspace_metadata(
    record: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """Extract workspace identity from accepted flat or nested metadata shapes."""
    workspace_record = record.get("workspace")
    workspace_metadata = metadata.get("workspace")
    workspace = workspace_record if isinstance(workspace_record, Mapping) else workspace_metadata
    workspace = workspace if isinstance(workspace, Mapping) else {}

    workspace_id = _as_optional_str(
        _first_present(record, metadata, "workspace_id", "workspaceId") or workspace.get("id")
    )
    workspace_name = _as_optional_str(
        _first_present(record, metadata, "workspace_name", "workspaceName") or workspace.get("name")
    )
    return workspace_id, workspace_name


def _source_picker_metadata(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return only source-picker-safe metadata fields for list/search payloads."""
    if record is None:
        return {}

    safe_metadata = _as_metadata_mapping(record.get("safe_metadata"))
    workspace_id, workspace_name = _workspace_metadata(record, safe_metadata)
    source_metadata: dict[str, Any] = {}

    status_value = _as_optional_str(
        _first_present(record, safe_metadata, "status", "processing_status", "chunking_status")
    )
    if status_value:
        source_metadata["status"] = status_value

    created_at = _as_optional_str(
        _first_present(record, safe_metadata, "created_at", "ingestion_date", "imported_at")
    )
    if created_at:
        source_metadata["created_at"] = created_at

    updated_at = _as_optional_str(_first_present(record, safe_metadata, "updated_at", "last_modified"))
    if updated_at:
        source_metadata["updated_at"] = updated_at

    if workspace_id:
        source_metadata["workspace_id"] = workspace_id
    if workspace_name:
        source_metadata["workspace_name"] = workspace_name

    bool_fields = {
        "workspace_artifact": ("workspace_artifact", "is_workspace_artifact"),
        "is_generated": ("is_generated", "generated"),
        "test_artifact": ("test_artifact", "is_test"),
    }
    for output_key, input_keys in bool_fields.items():
        value = _as_optional_bool(_first_present(record, safe_metadata, *input_keys))
        if value is not None:
            source_metadata[output_key] = value

    for output_key in ("artifact_kind", "source_kind"):
        value = _as_optional_str(_first_present(record, safe_metadata, output_key))
        if value:
            source_metadata[output_key] = value

    kind_value = _as_optional_str(_first_present(record, safe_metadata, "kind"))
    if kind_value and "artifact_kind" not in source_metadata:
        source_metadata["artifact_kind"] = kind_value

    return source_metadata


@router.get(
    "/keywords",
    summary="List media keywords",
)
async def list_media_keywords(
    query: str | None = Query(None, description="Optional substring filter for keyword suggestions."),
    limit: int = Query(100, ge=1, le=500, description="Maximum number of keywords to return."),
    db: Any = Depends(get_media_db_for_user),
) -> dict[str, list[str]]:
    normalized_query = str(query or "").strip()

    def read_in_worker() -> list[str]:
        with db.worker_connection_scope():
            return _api.search_keywords(db, query=normalized_query, limit=limit)

    try:
        if isinstance(db, MediaDbSession) and db.can_offload_read():
            keywords = await run_in_threadpool(read_in_worker)
        else:
            # Preserve the caller's transaction, private SQLite anchor, or injected reader.
            keywords = _api.search_keywords(db, query=normalized_query, limit=limit)
    except (DatabaseError, InputError) as exc:
        logger.error("Failed to search media keywords" if normalized_query else "Failed to list media keywords")
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to load media keywords",
        ) from exc

    return {"keywords": keywords}


def _should_delegate_media_search_to_email(
    *,
    search_params: SearchRequest,
    email_operator_enabled: bool,
) -> bool:
    explicit_mode = str(search_params.email_query_mode or "").strip().lower()
    media_types = _normalize_media_types(search_params.media_types)
    email_only_media_scope = bool(media_types) and all(media_type == "email" for media_type in media_types)

    if explicit_mode == "operators":
        if not email_operator_enabled:
            raise HTTPException(
                status_code=HTTP_422_UNPROCESSABLE,
                detail="email_query_mode='operators' is disabled by server configuration.",
            )
        if not email_only_media_scope:
            raise HTTPException(
                status_code=HTTP_422_UNPROCESSABLE,
                detail="email_query_mode='operators' requires media_types=['email'].",
            )
        return True

    if explicit_mode == "legacy":
        return False

    delegation_mode = str(settings.get("EMAIL_MEDIA_SEARCH_DELEGATION_MODE", "opt_in") or "").strip().lower()
    if delegation_mode not in _EMAIL_MEDIA_SEARCH_DELEGATION_MODES:
        logger.warning(
            "Invalid EMAIL_MEDIA_SEARCH_DELEGATION_MODE='{}'; falling back to 'opt_in'.",
            delegation_mode or "<empty>",
        )
        delegation_mode = "opt_in"

    return bool(delegation_mode == "auto_email" and email_operator_enabled and email_only_media_scope)


# Serve both the no-slash and trailing-slash forms directly. FastAPI's default
# redirect_slashes would 307 `/api/v1/media` -> `/api/v1/media/`, which turns
# every media-list call into a redirect round-trip for clients that send the
# no-slash form. Registering both paths on the same handler avoids that.
def _media_listing_response(
    rows: list[Any],
    *,
    db: Any,
    response: Response,
    if_none_match: str | None,
    current_page: int,
    results_per_page: int,
    total_items: int,
    total_pages: int,
    include_keywords: bool,
    trash: bool,
    include_media_types: bool = False,
) -> dict[str, Any]:
    """Project a single active or trash page and validate its complete representation."""
    items: list[dict[str, Any]] = []
    skipped_count = 0
    for row in rows or []:
        record = row if isinstance(row, Mapping) else None
        try:
            media_id = int(record["id"] if record is not None else row[0])
            title = record["title"] if record is not None else row[1]
            kind = record["type"] if record is not None else row[2]
        except (LookupError, TypeError, ValueError, OverflowError):
            logger.error("Skipping trashed media row with invalid id" if trash else "Skipping media row with invalid id")
            skipped_count += 1
            continue
        item = {"id": media_id, "title": str(title), "type": str(kind), "url": f"/api/v1/media/{media_id}"}
        if trash:
            deleted_at = record.get("trash_date") if record is not None else (row[4] if len(row) > 4 else None)
            if deleted_at is not None:
                item["deleted_at"] = deleted_at
        else:
            item.update(_source_picker_metadata(record))
        items.append(item)

    pagination = PaginationInfo(
        results_per_page=results_per_page,
        total_items=total_items,
        **build_page_pagination_meta(
            page=current_page, per_page=results_per_page, total=total_items, total_pages=total_pages,
        ).model_dump(),
    )
    payload: dict[str, Any] = {"items": items, "pagination": pagination.model_dump()}
    if include_keywords:
        keywords_map: dict[int, list[str]] = {}
        payload["keywords_available"] = True
        if items:
            try:
                keywords_map = _api.fetch_keywords_for_media_batch(db, [item["id"] for item in items])
            except Exception as exc:  # noqa: BLE001 - optional hydration must not discard a readable page
                logger.error(
                    "Keyword lookup failed for {} media page {} ({} per page): {}",
                    "trashed" if trash else "active", current_page, results_per_page, type(exc).__name__,
                )
                payload["keywords_available"] = False
        for item in items:
            item["keywords"] = keywords_map.get(item["id"], [])

    if include_media_types:
        try:
            payload["media_types"] = _api.get_distinct_media_types(db, limit=500)
        except (DatabaseError, InputError, TypeError) as exc:
            logger.warning("Media type lookup unavailable for listing: {}", type(exc).__name__)
    if skipped_count:
        payload["skipped_count"] = skipped_count

    etag = _cache.generate_etag(payload)
    response.headers["ETag"] = etag
    if is_not_modified(etag, if_none_match):
        response.status_code = status.HTTP_304_NOT_MODIFIED
        return {}
    return payload


def resolve_collection_media_ids(current_user: User, collection_id: int) -> list[int]:
    """Resolve ordered unique saved media IDs belonging to a user-owned Media Collection."""
    user_id = getattr(current_user, "id", None)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User identification required for collection filtering.",
        )
    try:
        collections_db = CollectionsDatabase.for_user(user_id=user_id)
        collection = collections_db.get_media_collection(int(collection_id), include_items=True)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media collection not found",
        ) from exc
    seen: set[int] = set()
    ordered_ids: list[int] = []
    for item in collection.items or []:
        mid = getattr(item, "media_id", None)
        if isinstance(mid, int) and mid > 0 and mid not in seen:
            seen.add(mid)
            ordered_ids.append(mid)
    return ordered_ids


_resolve_collection_media_ids = resolve_collection_media_ids


@router.get(
    "",
    summary="List Media",
    responses=_NOT_MODIFIED_OPENAPI_RESPONSE,
    include_in_schema=False,
)
@router.get(
    "/",
    summary="List Media (slash)",
    responses=_NOT_MODIFIED_OPENAPI_RESPONSE,
)
async def list_media_endpoint(
    request: Request,
    response: Response,
    current_user: User = Depends(get_request_user),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    results_per_page: int = Query(10, ge=1, description="Items per page"),
    include_keywords: bool = Query(
        False,
        description="Include associated keywords for each media item.",
    ),
    collection_id: Optional[int] = Query(
        None,
        ge=1,
        description="Optional server-side Media Collection ID to scope results.",
    ),
    db: Any = Depends(get_media_db_for_user),
    if_none_match: Optional[str] = Header(None),
    include_media_types: Annotated[
        bool, Query(description="Include up to 500 distinct types from the current user's active library.")
    ] = False,
) -> dict[str, Any]:
    """
    Return paginated list of active media items (basic fields only).

    Preserves existing TEST_MODE diagnostics and response shape while
    adding ETag support based on a deterministic serialization.
    """
    try:
        # TEST_MODE diagnostics (headers + log messages)
        try:
            if is_test_mode():
                db_path = getattr(db, "db_path_str", getattr(db, "db_path", "?"))
                headers = getattr(request, "headers", {}) or {}
                logger.warning(
                    "TEST_MODE: list_media db_path={} user_id={} auth_headers="
                    "{{'X-API-KEY': {{'present': {}}}}, 'Authorization': {{'present': {}}}}}",
                    db_path,
                    getattr(current_user, "id", "?"),
                    bool(headers.get("X-API-KEY")),
                    bool(headers.get("authorization")),
                )
        except _MEDIA_LISTING_NONCRITICAL_EXCEPTIONS:
            pass

        results_per_page = _api.bounded_media_page_size(results_per_page)
        if collection_id is not None:
            collection_media_ids = _resolve_collection_media_ids(current_user, collection_id)
            if not collection_media_ids:
                rows = []
                total_items = 0
                total_pages = 0
                current_page = page
            else:
                rows, total_items = _api.search_media(
                    db,
                    search_query=None,
                    media_ids_filter=collection_media_ids,
                    page=page,
                    results_per_page=results_per_page,
                    include_trash=False,
                    include_deleted=False,
                    picker_only=True,
                )
                total_pages = ceil(total_items / results_per_page) if results_per_page > 0 and total_items > 0 else 0
                current_page = page
        else:
            rows, total_pages, current_page, total_items = _api.get_paginated_files(
                db,
                page=page,
                results_per_page=results_per_page,
            )

        # Additional TEST_MODE summary + headers
        try:
            if is_test_mode():
                logger.warning(
                    "TEST_MODE: list_media summary page={} rpp={} total_items={} rows_returned={}",
                    page,
                    results_per_page,
                    total_items,
                    len(rows or []),
                )
                if response is not None:
                    db_path = getattr(db, "db_path_str", getattr(db, "db_path", "?"))
                    try:
                        response.headers["X-TLDW-DB-Path"] = str(db_path)
                        response.headers["X-TLDW-List-Total"] = str(int(total_items))
                    except _MEDIA_LISTING_COERCE_EXCEPTIONS:
                        pass
        except _MEDIA_LISTING_NONCRITICAL_EXCEPTIONS:
            pass

        return _media_listing_response(
            rows, db=db, response=response, if_none_match=if_none_match,
            current_page=current_page, results_per_page=results_per_page,
            total_items=total_items, total_pages=total_pages, include_keywords=include_keywords,
            trash=False, include_media_types=include_media_types,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error listing media")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list media",
        ) from exc


@router.get(
    "/trash",
    summary="List trashed media items",
    responses=_NOT_MODIFIED_OPENAPI_RESPONSE,
)
async def list_media_trash_endpoint(
    request: Request,
    response: Response,
    current_user: User = Depends(get_request_user),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    results_per_page: int = Query(10, ge=1, description="Items per page"),
    include_keywords: bool = Query(
        False,
        description="Include associated keywords for each media item.",
    ),
    db: Any = Depends(get_media_db_for_user),
    if_none_match: Optional[str] = Header(None),
    search: Annotated[
        str | None, Query(description="Case-insensitive substring of title, type, ID, or source URL.")
    ] = None,
) -> dict[str, Any]:
    """
    Return paginated list of trashed media items (basic fields only).
    """
    try:
        try:
            if is_test_mode():
                db_path = getattr(db, "db_path_str", getattr(db, "db_path", "?"))
                headers = getattr(request, "headers", {}) or {}
                logger.warning(
                    "TEST_MODE: list_media_trash db_path={} user_id={} auth_headers="
                    "{{'X-API-KEY': {{'present': {}}}}, 'Authorization': {{'present': {}}}}}",
                    db_path,
                    getattr(current_user, "id", "?"),
                    bool(headers.get("X-API-KEY")),
                    bool(headers.get("authorization")),
                )
        except _MEDIA_LISTING_NONCRITICAL_EXCEPTIONS:
            pass

        results_per_page = _api.bounded_media_page_size(results_per_page)
        rows, total_pages, current_page, total_items = _api.get_paginated_trash_files(
            db,
            page=page,
            results_per_page=results_per_page,
            **({"search": search} if search else {}),
        )

        try:
            if is_test_mode():
                logger.warning(
                    "TEST_MODE: list_media_trash summary page={} rpp={} total_items={} rows_returned={}",
                    page,
                    results_per_page,
                    total_items,
                    len(rows or []),
                )
                if response is not None:
                    db_path = getattr(db, "db_path_str", getattr(db, "db_path", "?"))
                    try:
                        response.headers["X-TLDW-DB-Path"] = str(db_path)
                        response.headers["X-TLDW-List-Total"] = str(int(total_items))
                    except _MEDIA_LISTING_COERCE_EXCEPTIONS:
                        pass
        except _MEDIA_LISTING_NONCRITICAL_EXCEPTIONS:
            pass

        return _media_listing_response(
            rows, db=db, response=response, if_none_match=if_none_match,
            current_page=current_page, results_per_page=results_per_page,
            total_items=total_items, total_pages=total_pages, include_keywords=include_keywords,
            trash=True,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error listing trashed media")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list trashed media",
        ) from exc


@router.post(
    "/trash/empty",
    summary="Empty media trash",
    dependencies=[
        Depends(RequirePermission(MEDIA_DELETE)),
        Depends(rbac_rate_limit("media.delete")),
    ],
)
async def empty_media_trash_endpoint(
    response: Response,
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """
    Permanently delete all items currently in trash.
    """
    try:
        media_ids = list_trashed_media_ids(db)

        # Chunked batch delete off the event loop (was one transaction + FTS
        # cleanup + RAG invalidation per item, synchronously on the loop).
        requested_ids = [int(mid) for mid in media_ids]
        deleted_ids: list[int] = []
        try:
            deleted_count = await asyncio.to_thread(
                _api.permanently_delete_items,
                db,
                requested_ids,
                deleted_ids_out=deleted_ids,
                trash_only=True,
            )
            if deleted_ids:
                deleted_set = set(deleted_ids)
                failed_ids = [mid for mid in requested_ids if mid not in deleted_set]
            elif deleted_count == len(requested_ids):
                failed_ids = []
            else:
                failed_ids = requested_ids[deleted_count:]
        except _MEDIA_LISTING_NONCRITICAL_EXCEPTIONS as exc:
            logger.error("Error permanently deleting trashed media batch: {}", exc, exc_info=True)
            deleted_set = set(deleted_ids)
            deleted_count = len(deleted_set)
            failed_ids = [mid for mid in requested_ids if mid not in deleted_set]

        remaining_count = -1
        try:
            remaining_count = count_trashed_media(db)
        except _MEDIA_LISTING_NONCRITICAL_EXCEPTIONS:
            pass

        logger.warning(
            "User {} emptied trash: deleted_count={} failed_count={} remaining_count={}",
            getattr(current_user, "id", "?"),
            deleted_count,
            len(failed_ids),
            remaining_count,
        )

        return {
            "deleted_count": deleted_count,
            "failed_count": len(failed_ids),
            "failed_ids": failed_ids,
            "remaining_count": remaining_count,
        }
    except Exception as exc:
        logger.error("Error emptying media trash")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to empty media trash",
        ) from exc


@router.get(
    "/metadata-search",
    summary="Search media by safe metadata",
    responses=_NOT_MODIFIED_OPENAPI_RESPONSE,
)
async def search_by_metadata(
    request: Request,
    response: Response,
    filters: Optional[str] = Query(
        None,
        description="JSON list of {field, op, value}",
    ),
    field: Optional[str] = Query(
        None,
        description="Literal scalar metadata key, indexed identifier, or discovery provider identifier",
    ),
    op: Optional[str] = Query(
        "icontains",
        description="eq|contains|icontains|startswith|endswith. Named metadata uses literal text. icontains ignores case.",
    ),
    value: Optional[str] = Query(
        None,
        description="Single filter value",
    ),
    match_mode: str = Query("all", description="all|any"),
    group_by_media: bool = Query(True, description="Return the latest matching version for each media item"),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    q: Optional[str] = Query(
        None,
        description="Optional text query against title/safe metadata",
    ),
    media_types: Optional[str] = Query(
        None,
        description="Optional comma-separated media types",
    ),
    must_have: Optional[str] = Query(
        None,
        description="Optional comma-separated required keywords",
    ),
    must_not_have: Optional[str] = Query(
        None,
        description="Optional comma-separated excluded keywords",
    ),
    date_start: Optional[str] = Query(
        None,
        description="Optional lower date bound (ISO 8601 string)",
    ),
    date_end: Optional[str] = Query(
        None,
        description="Optional upper date bound (ISO 8601 string)",
    ),
    sort_by: Optional[str] = Query(
        None,
        description="Optional sort override: date_desc|date_asc|title_asc|title_desc",
    ),
    collection_id: Optional[int] = Query(
        None,
        ge=1,
        description="Optional server-side Media Collection ID to scope results.",
    ),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    if_none_match: Optional[str] = Header(None),
) -> dict[str, Any]:
    """
    Search media items based on version safe_metadata fields and identifier indices.

    Mirrors the legacy implementation while adding basic ETag support.
    """
    try:
        flt_list: list[dict[str, Any]] = []
        import json as _json

        if filters:
            try:
                parsed = _json.loads(filters)
                if isinstance(parsed, list):
                    for f in parsed:
                        if isinstance(f, dict) and "field" in f and "value" in f:
                            flt_list.append(
                                {
                                    "field": f["field"],
                                    "op": f.get("op", "icontains"),
                                    "value": f["value"],
                                }
                            )
            except Exception as je:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid 'filters' JSON: {je}",
                ) from je
        elif field and value is not None:
            flt_list.append(
                {
                    "field": field,
                    "op": op or "icontains",
                    "value": value,
                }
            )

        # Normalize identifier filters where applicable (doi/pmid/pmcid/arxiv_id)
        norm_fields = {
            "doi",
            "pmid",
            "pmcid",
            "arxiv_id",
            "DOI",
            "PMID",
            "PMCID",
            "arXiv",
            "ArXiv",
        }
        canonical_order = ("doi", "pmid", "pmcid", "arxiv_id", "s2_paper_id")
        normalized_filters: list[dict[str, Any]] = []
        for f in flt_list or []:
            try:
                fld = f.get("field")
                if fld in norm_fields:
                    norm = normalize_safe_metadata({fld: f.get("value")})
                    key = next(
                        (k for k in canonical_order if k in norm),
                        (fld or "").lower(),
                    )
                    val = norm.get(key, f.get("value"))
                    normalized_filters.append(
                        {
                            "field": key,
                            "op": f.get("op", "icontains"),
                            "value": val,
                        }
                    )
                else:
                    normalized_filters.append(f)
            except ValueError as ve:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(ve),
                ) from ve

        optional_search_kwargs: dict[str, Any] = {}

        text_query = (q or "").strip()
        if text_query:
            optional_search_kwargs["text_query"] = text_query

        normalized_media_types = [value.lower() for value in _parse_csv_values(media_types)]
        if normalized_media_types:
            optional_search_kwargs["media_types"] = normalized_media_types

        must_have_keywords = _parse_csv_values(must_have)
        if must_have_keywords:
            optional_search_kwargs["must_have_keywords"] = must_have_keywords

        must_not_have_keywords = _parse_csv_values(must_not_have)
        if must_not_have_keywords:
            optional_search_kwargs["must_not_have_keywords"] = must_not_have_keywords

        normalized_date_start = (date_start or "").strip()
        if normalized_date_start:
            optional_search_kwargs["date_start"] = normalized_date_start

        normalized_date_end = (date_end or "").strip()
        if normalized_date_end:
            optional_search_kwargs["date_end"] = normalized_date_end

        normalized_sort_by = (sort_by or "").strip().lower()
        if normalized_sort_by:
            optional_search_kwargs["sort_by"] = normalized_sort_by

        if collection_id is not None:
            collection_media_ids = resolve_collection_media_ids(current_user, collection_id)
            if not collection_media_ids:
                rows: list[dict[str, Any]] = []
                total = 0
            else:
                optional_search_kwargs["media_ids_filter"] = collection_media_ids
                rows, total = db.search_by_safe_metadata(
                    filters=normalized_filters or None,
                    match_all=(match_mode.lower() == "all"),
                    page=page,
                    per_page=per_page,
                    group_by_media=group_by_media,
                    **optional_search_kwargs,
                )
        else:
            rows, total = db.search_by_safe_metadata(
                filters=normalized_filters or None,
                match_all=(match_mode.lower() == "all"),
                page=page,
                per_page=per_page,
                group_by_media=group_by_media,
                **optional_search_kwargs,
            )

        for r in rows:
            sm = r.get("safe_metadata")
            if isinstance(sm, str):
                try:
                    r["safe_metadata"] = _json.loads(sm)
                except _MEDIA_LISTING_COERCE_EXCEPTIONS:
                    r["safe_metadata"] = None

        total_pages = (total + per_page - 1) // per_page
        payload: dict[str, Any] = {
            "results": rows,
            "pagination": build_page_pagination_meta(
                page=page,
                per_page=per_page,
                total=total,
                total_pages=total_pages,
            ).model_dump(),
        }

        etag = _cache.generate_etag(payload)
        response.headers["ETag"] = etag
        if is_not_modified(etag, if_none_match):
            response.status_code = status.HTTP_304_NOT_MODIFIED
            return {}

        return payload
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Metadata search error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error performing metadata search",
        ) from exc


async def _validate_identifier_query(
    doi: Optional[str] = Query(None),
    pmid: Optional[str] = Query(None),
    pmcid: Optional[str] = Query(None),
    arxiv_id: Optional[str] = Query(None),
    s2_paper_id: Optional[str] = Query(None),
) -> bool:
    """
    Early validation for /by-identifier to ensure malformed IDs return 400 before auth/DB.

    Uses normalize_safe_metadata which raises ValueError for invalid DOI/PMID/PMCID.
    """
    raw: dict[str, Any] = {}
    if doi is not None:
        raw["doi"] = doi
    if pmid is not None:
        raw["pmid"] = pmid
    if pmcid is not None:
        raw["pmcid"] = pmcid
    if arxiv_id is not None:
        raw["arxiv_id"] = arxiv_id
    if s2_paper_id is not None:
        raw["s2_paper_id"] = s2_paper_id

    try:
        if raw:
            normalize_safe_metadata(raw)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one identifier",
            )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        ) from ve
    return True


@router.get(
    "/by-identifier",
    summary="Find media by standard identifier (DOI/PMID/PMCID/arXiv/S2)",
    dependencies=[Depends(_validate_identifier_query)],
    responses=_NOT_MODIFIED_OPENAPI_RESPONSE,
)
async def get_by_identifier(
    request: Request,
    response: Response,
    doi: Optional[str] = Query(None),
    pmid: Optional[str] = Query(None),
    pmcid: Optional[str] = Query(None),
    arxiv_id: Optional[str] = Query(None),
    s2_paper_id: Optional[str] = Query(None),
    group_by_media: bool = Query(True),
    db: Optional[Any] = Depends(try_get_media_db_for_user),
    if_none_match: Optional[str] = Header(None),
) -> dict[str, Any]:
    """
    Quick lookup by canonical identifiers. Returns latest matching version per media by default.
    """
    try:
        flt_list: list[dict[str, Any]] = []
        raw_filters: list[dict[str, Any]] = []
        if doi:
            raw_filters.append({"field": "doi", "op": "eq", "value": doi})
        if pmid:
            raw_filters.append({"field": "pmid", "op": "eq", "value": pmid})
        if pmcid:
            raw_filters.append({"field": "pmcid", "op": "eq", "value": pmcid})
        if arxiv_id:
            raw_filters.append({"field": "arxiv_id", "op": "eq", "value": arxiv_id})
        if s2_paper_id:
            raw_filters.append({"field": "s2_paper_id", "op": "eq", "value": s2_paper_id})

        for f in raw_filters:
            try:
                if f["field"] != "s2_paper_id":
                    norm = normalize_safe_metadata({f["field"]: f["value"]})
                else:
                    norm = {f["field"]: f["value"]}
                canonical_order = ("doi", "pmid", "pmcid", "arxiv_id", "s2_paper_id")
                key = next(
                    (k for k in canonical_order if k in norm),
                    (f["field"] or "").lower(),
                )
                val = norm.get(key, f["value"])
                flt_list.append({"field": key, "op": f["op"], "value": val})
            except ValueError as ve:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(ve),
                ) from ve

        if not flt_list:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one identifier",
            )
        if db is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Media DB initialization failed",
            )

        rows, total = db.search_by_safe_metadata(
            filters=flt_list,
            match_all=True,
            page=1,
            per_page=50,
            group_by_media=group_by_media,
        )

        import json as _json

        for r in rows:
            sm = r.get("safe_metadata")
            if isinstance(sm, str):
                try:
                    r["safe_metadata"] = _json.loads(sm)
                except _MEDIA_LISTING_COERCE_EXCEPTIONS:
                    r["safe_metadata"] = None

        payload: dict[str, Any] = {"results": rows, "total": total}
        etag = _cache.generate_etag(payload)
        response.headers["ETag"] = etag
        if is_not_modified(etag, if_none_match):
            response.status_code = status.HTTP_304_NOT_MODIFIED
            return {}

        return payload
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Identifier lookup error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error in identifier lookup",
        ) from exc


@router.post(
    "/search",
    status_code=status.HTTP_200_OK,
    summary="Search Media Items",
    response_model=MediaListResponse,
    responses=_NOT_MODIFIED_OPENAPI_RESPONSE,
)
async def search_media_items(
    request: Request,
    search_params: SearchRequest = Body(...),
    page: int = Query(1, ge=1, description="Page number"),
    results_per_page: int = Query(
        10,
        ge=1,
        le=100,
        description="Results per page",
    ),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    if_none_match: Optional[str] = Header(None),
) -> Response:
    """
    Search across media items based on various criteria.

    Preserves the legacy response envelope while using centralized
    ETag helpers for conditional responses.
    """
    try:
        allowed_collection_ids: set[int] | None = None
        if search_params.collection_id is not None:
            allowed_collection_ids = set(
                _resolve_collection_media_ids(current_user, search_params.collection_id)
            )
            if not allowed_collection_ids:
                items_data = []
                total_items = 0
            else:
                items_data = None  # type: ignore[assignment]
                total_items = 0
        else:
            items_data = None  # type: ignore[assignment]
            total_items = 0

        query_text_for_match: Optional[str] = None
        if search_params.exact_phrase:
            query_text_for_match = f'"{search_params.exact_phrase.strip()}"'
        elif search_params.query:
            query_text_for_match = search_params.query.strip()

        email_operator_enabled = bool(settings.get("EMAIL_OPERATOR_SEARCH_ENABLED", True))
        use_email_operator_bridge = _should_delegate_media_search_to_email(
            search_params=search_params,
            email_operator_enabled=email_operator_enabled,
        )
        if items_data is not None:
            pass
        elif use_email_operator_bridge:
            if allowed_collection_ids is not None:
                matched_email_items: list[dict[str, Any]] = []
                batch_limit = 500
                batch_offset = 0
                while True:
                    email_rows, raw_email_total = db.search_email_messages(
                        query=query_text_for_match,
                        include_deleted=False,
                        limit=batch_limit,
                        offset=batch_offset,
                    )
                    if not email_rows:
                        break
                    for row in email_rows:
                        media_id_raw = row.get("media_id")
                        try:
                            media_id = int(media_id_raw)
                        except (TypeError, ValueError):
                            continue
                        if media_id not in allowed_collection_ids:
                            continue
                        title_value = row.get("media_title") or row.get("subject") or f"Email {media_id}"
                        matched_email_items.append(
                            {
                                "id": media_id,
                                "title": str(title_value),
                                "type": "email",
                            }
                        )
                    batch_offset += len(email_rows)
                    if len(email_rows) < batch_limit or (raw_email_total and batch_offset >= raw_email_total):
                        break
                total_items = len(matched_email_items)
                start_idx = (page - 1) * results_per_page
                items_data = matched_email_items[start_idx : start_idx + results_per_page]
            else:
                email_rows, total_items = db.search_email_messages(
                    query=query_text_for_match,
                    include_deleted=False,
                    limit=results_per_page,
                    offset=(page - 1) * results_per_page,
                )
                items_data = []
                for row in email_rows:
                    media_id_raw = row.get("media_id")
                    try:
                        media_id = int(media_id_raw)
                    except (TypeError, ValueError):
                        continue
                    title_value = row.get("media_title") or row.get("subject") or f"Email {media_id}"
                    items_data.append(
                        {
                            "id": media_id,
                            "title": str(title_value),
                            "type": "email",
                        }
                    )
        else:
            items_data, total_items = _api.search_media(
                db,
                search_query=query_text_for_match,
                search_fields=search_params.fields,
                media_types=search_params.media_types,
                date_range=search_params.date_range,
                must_have_keywords=search_params.must_have,
                must_not_have_keywords=search_params.must_not_have,
                sort_by=search_params.sort_by,
                boost_fields=search_params.boost_fields,
                media_ids_filter=list(allowed_collection_ids) if allowed_collection_ids is not None else None,
                page=page,
                results_per_page=results_per_page,
                include_trash=False,
                include_deleted=False,
                picker_only=True,
            )

        formatted_items = [
            MediaListItem(
                id=item["id"],
                title=item["title"],
                type=item["type"],
                url=f"/api/v1/media/{item['id']}",
                **_source_picker_metadata(item),
            )
            for item in items_data
        ]

        total_pages = ceil(total_items / results_per_page) if results_per_page > 0 and total_items > 0 else 0

        pagination_info = PaginationInfo(
            results_per_page=results_per_page,
            total_items=total_items,
            **build_page_pagination_meta(
                page=page,
                per_page=results_per_page,
                total=total_items,
                total_pages=total_pages,
            ).model_dump(),
        )

        try:
            response_obj = MediaListResponse(
                items=formatted_items,
                pagination=pagination_info,
            )

            payload_dict = response_obj.model_dump(exclude_none=True)
            payload_dict["results"] = payload_dict.get("items", [])

            etag = _cache.generate_etag(payload_dict)
            if is_not_modified(etag, if_none_match):
                return Response(
                    status_code=status.HTTP_304_NOT_MODIFIED,
                    headers={"ETag": etag},
                )

            import json

            response_json = json.dumps(payload_dict)
            return Response(
                content=response_json,
                media_type="application/json",
                headers={"ETag": etag},
            )
        except Exception as ve:
            logger.debug(
                "Data causing validation error in search: items_count={}, " "pagination={}",
                len(formatted_items),
                pagination_info.model_dump_json(indent=2) if pagination_info else "None",
            )
            logger.error(
                f"Pydantic validation error creating MediaListResponse for search: {ve}",
                exc_info=True,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal server error: Response creation failed.",
            ) from ve
    except InputError as exc:
        logger.warning(
            f"Invalid email operator query for media search bridge: {exc}",
            exc_info=True,
        )
        raise map_db_error_to_http(exc) from exc
    except ValueError as ve:
        logger.warning(
            f"Invalid parameters for media search: {ve}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE,
            detail=str(ve),
        ) from ve
    except DatabaseError as exc:
        logger.error("Database error during media search")
        raise map_db_error_to_http(
            exc,
            default_detail="A database error occurred during the search.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            f"Unexpected error in search_media_items endpoint: {exc}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal server error occurred.",
        ) from exc


__all__ = ["router"]
