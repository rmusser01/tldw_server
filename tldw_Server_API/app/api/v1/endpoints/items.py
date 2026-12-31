from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from loguru import logger
from starlette.concurrency import run_in_threadpool

import tldw_Server_API.app.core.DB_Management.media_db.api as _api
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.items_schemas import (
    Item,
    ItemsBulkRequest,
    ItemsBulkResponse,
    ItemsBulkResult,
    ItemsListResponse,
)
from tldw_Server_API.app.api.v1.schemas.pagination import PagePaginationMeta
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.legacy_media_items import domain_from_url, iter_media_item_fields
from tldw_Server_API.app.api.v1.utils.pagination import build_page_pagination_meta
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, ContentItemRow
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    DatabaseError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.filing import attach_article_filings
from tldw_Server_API.app.core.Watchlists.reading_sync import ConfirmReadCopies, ReadingSync

router = APIRouter(prefix="/items", tags=["items"])

_ITEMS_COERCE_EXCEPTIONS = (
    AttributeError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)

_ITEMS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    DatabaseError,
    ImportError,
    InputError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)


def _items_pagination(*, total: int, page: int, size: int) -> PagePaginationMeta:
    total_pages = (total + size - 1) // size if total > 0 else 0
    return build_page_pagination_meta(
        page=page,
        per_page=size,
        total=total,
        total_pages=total_pages,
    )


def reader_conflict(exc: ReaderConflict) -> HTTPException:
    """Give legacy clients a complete, server-bound confirmation challenge."""
    if isinstance(exc, ConfirmReadCopies):
        return HTTPException(status_code=409, detail={"code": str(exc), **exc.preview.model_dump(mode="json")})
    return HTTPException(status_code=409, detail=str(exc))


@router.get("", response_model=ItemsListResponse, summary="Unified items list across origins")
async def list_items(
    ids: list[int] | None = Query(None, description="Filter by item IDs"),
    q: str | None = Query(None, description="Search query (title/content)"),
    tags: list[str] | None = Query(None, description="Require these tags (names)"),
    domain: str | None = Query(None, description="Filter by domain (hostname)"),
    date_from: str | None = Query(None, description="ISO start date inclusive"),
    date_to: str | None = Query(None, description="ISO end date inclusive"),
    status_filter: list[str] | None = Query(None, description="Filter by status (e.g., saved, read)"),
    favorite: bool | None = Query(None, description="Filter by favorite flag"),
    origin: str | None = Query(None, description="Filter by origin (watchlist, reading, etc.)"),
    job_id: int | None = Query(None, description="Filter by job_id"),
    run_id: int | None = Query(None, description="Filter by run_id"),
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_media_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
):
    must_have_keywords = tags or []
    # Prepare date range
    dr = None
    date_from_iso = None
    date_to_iso = None
    try:
        start_dt = datetime.fromisoformat(date_from) if date_from else None
        end_dt = datetime.fromisoformat(date_to) if date_to else None
        if start_dt or end_dt:
            dr = {"start_date": start_dt, "end_date": end_dt}
        if start_dt:
            date_from_iso = start_dt.isoformat()
        if end_dt:
            date_to_iso = end_dt.isoformat()
    except _ITEMS_COERCE_EXCEPTIONS:
        raise HTTPException(status_code=422, detail="invalid_date_range") from None

    # Query collections layer first
    try:
        coll_rows, coll_total = collections_db.list_content_items(
            ids=ids,
            q=q,
            tags=tags,
            domain=domain,
            date_from=date_from_iso,
            date_to=date_to_iso,
            status=status_filter,
            favorite=favorite,
            job_id=job_id,
            run_id=run_id,
            origin=origin,
            page=page,
            size=size,
        )
    except _ITEMS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("collections items query failed")
        raise HTTPException(status_code=500, detail="items_query_failed") from e

    if coll_total > 0:
        items = [_content_item_to_schema(row) for row in coll_rows]
        await run_in_threadpool(attach_article_filings, current_user.id, collections_db, items)
        return ItemsListResponse(
            items=items,
            total=coll_total,
            page=page,
            size=size,
            pagination=_items_pagination(total=coll_total, page=page, size=size),
        )

    if origin or status_filter or favorite is not None or job_id is not None or run_id is not None:
        return ItemsListResponse(
            items=[],
            total=0,
            page=page,
            size=size,
            pagination=_items_pagination(total=0, page=page, size=size),
        )

    # Legacy fallback to Media DB when collections layer has no data
    try:
        rows, total = _api.search_media(
            db,
            search_query=q,
            search_fields=["title", "content"],
            media_types=None,
            date_range=dr,
            must_have_keywords=must_have_keywords,
            must_not_have_keywords=None,
            sort_by="last_modified_desc",
            media_ids_filter=ids,
            domain=domain,
            page=page,
            results_per_page=size,
            include_analysis=True,
            include_trash=False,
            include_deleted=False,
        )
    except (InputError, DatabaseError) as e:
        raise map_db_error_to_http(e, default_detail="items_query_failed") from e
    except _ITEMS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("items list failed")
        raise HTTPException(status_code=500, detail="items_query_failed") from e

    return ItemsListResponse(
        items=_media_rows_to_items(rows, db=db),
        total=total,
        page=page,
        size=size,
        pagination=_items_pagination(total=total, page=page, size=size),
    )


@router.get("/{item_id}", response_model=Item, summary="Get unified item by ID")
async def get_item(
    item_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_media_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
):
    try:
        row = collections_db.get_content_item(item_id)
        item = _content_item_to_schema(row)
        await run_in_threadpool(attach_article_filings, current_user.id, collections_db, [item])
        return item
    except KeyError:
        pass
    except _ITEMS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("collections item fetch failed")
        raise HTTPException(status_code=500, detail="item_fetch_failed") from e

    try:
        row = collections_db.get_content_item_by_media_id(item_id)
        item = _content_item_to_schema(row)
        await run_in_threadpool(attach_article_filings, current_user.id, collections_db, [item])
        return item
    except KeyError:
        pass
    except _ITEMS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("collections item fetch by media_id failed")
        raise HTTPException(status_code=500, detail="item_fetch_failed") from e

    try:
        rows, _total = _api.search_media(
            db,
            search_query=None,
            search_fields=["title", "content"],
            media_types=None,
            date_range=None,
            must_have_keywords=None,
            must_not_have_keywords=None,
            sort_by="last_modified_desc",
            media_ids_filter=[item_id],
            page=1,
            results_per_page=1,
            include_analysis=True,
            include_trash=False,
            include_deleted=False,
        )
    except (InputError, DatabaseError) as e:
        raise map_db_error_to_http(e, default_detail="item_fetch_failed") from e
    except _ITEMS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("media item fetch failed")
        raise HTTPException(status_code=500, detail="item_fetch_failed") from e

    if not rows:
        raise HTTPException(status_code=404, detail="item_not_found")
    return _media_rows_to_items(rows, db=db)[0]


def _content_item_to_schema(row: ContentItemRow) -> Item:
    domain = row.domain or domain_from_url(row.url)
    summary = row.summary
    if not summary:
        metadata = {}
        if row.metadata_json:
            try:
                import json as _json

                metadata = _json.loads(row.metadata_json)
            except _ITEMS_COERCE_EXCEPTIONS:
                metadata = {}
        summary = metadata.get("summary")
    return Item(
        id=int(row.id),
        content_item_id=int(row.id),
        uid=getattr(row, "uid", None) or None,
        read_version=getattr(row, "read_version", 0),
        read_at=getattr(row, "read_at", None),
        is_read=getattr(row, "read_at", None) is not None,
        media_id=(int(row.media_id) if row.media_id is not None else None),
        title=row.title or "Untitled",
        url=row.url,
        domain=domain or "",
        summary=summary,
        published_at=row.published_at,
        status=row.status,
        favorite=bool(row.favorite),
        tags=row.tags,
        type=row.origin,
    )


def _media_rows_to_items(rows: list[dict[str, Any]], *, db: Any) -> list[Item]:
    """Add unified-item identity and defaults to the selected media page."""
    return [
        Item(**fields, media_id=fields["id"], type=row.get("type") or None)
        for row, fields in iter_media_item_fields(db, rows)
    ]


@router.post("/bulk", response_model=ItemsBulkResponse, summary="Bulk update content items")
async def bulk_update_items(
    payload: ItemsBulkRequest,
    current_user: User = Depends(get_request_user),
    collections_db=Depends(get_collections_db_for_user),
) -> ItemsBulkResponse:
    """Offload both unified and reading-list alias updates to a worker thread."""
    result: ItemsBulkResponse = await run_in_threadpool(_update_items, payload, current_user, collections_db)
    return result


def _update_items(
    payload: ItemsBulkRequest, current_user: User, collections_db: CollectionsDatabase
) -> ItemsBulkResponse:
    """Handle explicit reading as a single decision over a deduplicated article set."""
    item_ids = [int(item_id) for item_id in payload.item_ids or []]
    if not item_ids:
        raise HTTPException(status_code=422, detail="item_ids_required")

    action = payload.action
    if action == "set_status" and not payload.status:
        raise HTTPException(status_code=422, detail="status_required")
    if action == "set_favorite" and payload.favorite is None:
        raise HTTPException(status_code=422, detail="favorite_required")
    if action in {"add_tags", "remove_tags", "replace_tags"} and not payload.tags:
        raise HTTPException(status_code=422, detail="tags_required")

    seen: set[int] = set()
    unique_ids: list[int] = []
    for item_id in item_ids:
        if item_id in seen:
            continue
        seen.add(item_id)
        unique_ids.append(item_id)

    alias = (payload.status or "").strip().lower() if action == "set_status" else action
    if alias in {"read", "unread"}:
        try:
            sync = ReadingSync(WatchlistsDatabase.for_user(current_user.id), collections_db)
            read_result = sync.update_articles(
                unique_ids,
                alias == "read",
                selection_id=payload.selection_id,
                operation_id=payload.operation_id,
                item_uids=payload.item_uids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="item_not_found") from exc
        except ReaderConflict as exc:
            raise reader_conflict(exc) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="invalid_reader_selection") from exc
        return ItemsBulkResponse(
            total=len(unique_ids),
            succeeded=len(unique_ids),
            failed=0,
            results=[ItemsBulkResult(item_id=item_id, success=True) for item_id in unique_ids],
            read_result=read_result,
        )

    try:
        collections_db.mutation_uids(unique_ids, observed=payload.item_uids)
    except ReaderConflict as exc:
        raise reader_conflict(exc) from exc
    except _ITEMS_NONCRITICAL_EXCEPTIONS:
        logger.error("bulk_update_items failed")
        return ItemsBulkResponse(
            total=len(unique_ids),
            succeeded=0,
            failed=len(unique_ids),
            results=[ItemsBulkResult(item_id=item_id, success=False, error="update_failed") for item_id in unique_ids],
        )
    results: list[ItemsBulkResult] = []
    succeeded = 0
    failed = 0

    for item_id in unique_ids:
        try:
            if action == "set_status":
                collections_db.update_content_item(item_id, status=payload.status)
            elif action == "set_favorite":
                collections_db.update_content_item(item_id, favorite=payload.favorite)
            elif action in {"add_tags", "remove_tags", "replace_tags"}:
                collections_db.update_content_item(item_id, tags=payload.tags, tag_action=action)
            elif action == "delete":
                if payload.hard:
                    collections_db.delete_content_item(item_id)
                else:
                    collections_db.update_content_item(item_id, status="archived")
            else:
                raise HTTPException(status_code=422, detail="unsupported_action")
            results.append(ItemsBulkResult(item_id=item_id, success=True))
            succeeded += 1
        except KeyError:
            results.append(ItemsBulkResult(item_id=item_id, success=False, error="item_not_found"))
            failed += 1
        except HTTPException as exc:
            results.append(ItemsBulkResult(item_id=item_id, success=False, error=str(exc.detail)))
            failed += 1
        except (*_ITEMS_NONCRITICAL_EXCEPTIONS, BackendDatabaseError):
            logger.error("bulk_update_items failed")
            results.append(ItemsBulkResult(item_id=item_id, success=False, error="update_failed"))
            failed += 1

    return ItemsBulkResponse(
        total=len(unique_ids),
        succeeded=succeeded,
        failed=failed,
        results=results,
    )
