# Document Outline/TOC Extraction Endpoint
# Extracts table of contents from PDF documents using PyMuPDF
#
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.document_outline import (
    DocumentOutlineResponse,
)
from tldw_Server_API.app.core.Media.document_outline import (
    MAX_OUTLINE_FILE_SIZE,
    _check_pymupdf_available,
    _extract_pdf_outline,
)
from tldw_Server_API.app.core.Media.pdf_original import OriginalLookupError, OriginalTooLarge, load_pdf_original
from tldw_Server_API.app.core.Storage.storage_interface import StorageError

router = APIRouter(tags=["Document Workspace"])


@router.get(
    "/{media_id:int}/outline",
    status_code=status.HTTP_200_OK,
    summary="Get Document Outline/Table of Contents",
    response_model=DocumentOutlineResponse,
    responses={
        200: {"description": "Outline retrieved (may be empty if document has no TOC or is not a PDF)"},
        404: {"description": "Media item not found"},
        413: {"description": "File too large for outline extraction (max 500MB)"},
        500: {"description": "Server error (database, storage, or extraction failure)"},
        501: {"description": "PyMuPDF dependency not installed on server"},
    },
)
async def get_document_outline(
    media_id: int = Path(..., description="The ID of the media item"),
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> DocumentOutlineResponse:
    """
    Extract and return the table of contents/outline from a document.

    Currently supports PDF files. Returns outline entries with heading level,
    title, and page number.

    ## Response Pattern (Graceful Degradation)

    This endpoint uses graceful degradation - it returns HTTP 200 with
    `has_outline=false` in cases where outline extraction is not possible
    but the request itself was valid:

    - **200 with outline**: PDF with embedded TOC
    - **200 with empty outline**: Any of:
      - PDF without embedded TOC
      - Non-PDF media type (video, audio, etc.)
      - File not stored or missing from storage
      - Non-PDF MIME type

    HTTP errors are reserved for actual failures:

    - **404**: Media ID does not exist
    - **413**: File exceeds 500MB size limit
    - **500**: Database error, storage error, or extraction crash
    - **501**: PyMuPDF library not installed on server

    ## Outline Entry Fields

    - `level`: Heading depth (1 = top-level chapter, 2-6 = sub-headings)
    - `title`: Text of the outline entry
    - `page`: 1-indexed page number the entry links to
    """
    logger.debug(
        "Fetching document outline for media_id={}, user_id={}",
        media_id,
        getattr(current_user, "id", "?"),
    )

    # 0. Check PyMuPDF availability early
    if not _check_pymupdf_available():
        logger.error("PyMuPDF not installed - cannot extract document outline")
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="PDF outline extraction is not available. PyMuPDF is not installed.",
        )

    # 1. Verify media item exists
    try:
        media = db.get_media_status_by_id(media_id, include_deleted=False, include_trash=False)
    except Exception as e:
        logger.error("Database error fetching media item")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while fetching media item",
        ) from e

    if not media:
        logger.warning(
            "Media not found for outline extraction: {} (user: {})",
            media_id,
            getattr(current_user, "id", "?"),
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media not found or is inactive/trashed",
        )

    try:
        pdf_file = await load_pdf_original(db, media_id, media)
    except OriginalLookupError as exc:
        logger.error("Database error fetching original file for outline extraction")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while fetching media item",
        ) from exc
    except OriginalTooLarge as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large for outline extraction. Maximum size is {MAX_OUTLINE_FILE_SIZE // (1024 * 1024)} MB.",
        ) from exc
    except StorageError as e:
        logger.error("Storage error retrieving file for outline")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error accessing file storage",
        ) from e

    if pdf_file is None:
        return DocumentOutlineResponse(media_id=media_id, has_outline=False, entries=[], total_pages=0)

    try:
        with pdf_file:
            entries, total_pages = await asyncio.to_thread(_extract_pdf_outline, pdf_file)

        return DocumentOutlineResponse(
            media_id=media_id,
            has_outline=len(entries) > 0,
            entries=entries,
            total_pages=total_pages,
        )

    except Exception as e:
        logger.error("Error extracting document outline")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error extracting document outline",
        ) from e


__all__ = ["router"]
