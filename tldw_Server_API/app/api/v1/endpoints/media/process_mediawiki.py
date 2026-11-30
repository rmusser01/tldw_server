from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from collections.abc import Awaitable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from threading import Event
from typing import Any, TypeVar

import aiofiles
import anyio
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from loguru import logger
from pydantic import ValidationError
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.backpressure import (
    guard_backpressure_and_quota,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.media_mediawiki_deps import (
    get_mediawiki_form_data,
)
from tldw_Server_API.app.api.v1.API_Deps.media_route_deps import (
    media_create_dependencies,
)
from tldw_Server_API.app.api.v1.API_Deps.storage_quota_guard import guard_storage_quota
from tldw_Server_API.app.api.v1.schemas.media_request_models import (
    MediaWikiDumpOptionsForm,
    ProcessedMediaWikiPage,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession
from tldw_Server_API.app.core.Ingestion_Media_Processing.input_sourcing import (
    TempDirManager,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki.Media_Wiki import (
    ALLOWED_MEDIAWIKI_DUMP_EXTENSIONS,
    MAX_MEDIAWIKI_FILE_SIZE_BYTES,
)
from tldw_Server_API.app.core.Utils.Utils import sanitize_filename
import tldw_Server_API.app.core.DB_Management.media_db.api as _api
import tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki.Media_Wiki as _Media_Wiki

router = APIRouter()

ALLOWED_DUMP_MIME_TYPES = frozenset(
    {
        "application/xml",
        "text/xml",
        "application/x-xml",
        "text/plain",
        "application/octet-stream",
        "application/gzip",
        "application/x-gzip",
        "application/x-gzip-compressed",
        "application/bzip2",
        "application/x-bzip2",
        "application/x-bzip",
    }
)


def _validate_dump_filename(filename: str) -> None:
    """Validate dump file has an allowed extension."""
    base_name = Path(filename).name
    lower = base_name.lower()
    if not any(lower.endswith(ext) for ext in ALLOWED_MEDIAWIKI_DUMP_EXTENSIONS):
        allowed = ", ".join(sorted(ALLOWED_MEDIAWIKI_DUMP_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Allowed: {allowed}",
        )


def _validate_dump_content_type(content_type: str | None) -> None:
    """Validate dump file content type when provided."""
    if not content_type:
        return
    normalized = content_type.split(";", 1)[0].strip().lower()
    if normalized and normalized not in ALLOWED_DUMP_MIME_TYPES:
        allowed = ", ".join(sorted(ALLOWED_DUMP_MIME_TYPES))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid content type '{content_type}'. Allowed: {allowed}",
        )


def _validate_dump_magic_bytes(first_chunk: bytes, filename: str) -> None:
    """Validate file headers for XML, gzip, or bzip2 dumps."""
    lower = Path(filename).name.lower()
    if lower.endswith((".gz", ".xml.gz")):
        if len(first_chunk) < 2 or not first_chunk.startswith(b"\x1f\x8b"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Gzip dump file has invalid header.",
            )
        return
    if lower.endswith((".bz2", ".xml.bz2")):
        if len(first_chunk) < 3 or not first_chunk.startswith(b"BZh"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Bzip2 dump file has invalid header.",
            )
        return
    stripped = first_chunk.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not stripped.startswith(b"<"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="XML dump file has invalid header.",
        )


def _parse_namespaces(namespaces_str: str | None) -> list[int] | None:
    if not namespaces_str:
        return None
    return [int(ns.strip()) for ns in namespaces_str.split(",")]


def _build_mediawiki_checkpoint_scope(*, user_id: str, media_db: Any) -> str:
    """Return a stable checkpoint identity matching the request's DB scope."""
    return json.dumps(
        {
            "org_id": getattr(media_db, "org_id", None),
            "team_id": getattr(media_db, "team_id", None),
            "user_id": user_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _remove_staged_dump(directory: Path) -> None:
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("Failed to cleanup temporary directory")


class _MediaWikiBody:
    """Pull one NDJSON line per network send on the importer's owning thread."""

    def __init__(self, lines: Generator[str, None, None], directory: Path, stopped: Event) -> None:
        self._lines = lines
        self._directory = directory
        self._stopped = stopped
        self._context = copy_context()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mediawiki-import")
        self._submitted = False
        self._closing: asyncio.Future[None] | None = None

    def __aiter__(self) -> _MediaWikiBody:
        return self

    async def __anext__(self) -> str:
        if self._closing is not None:
            raise StopAsyncIteration
        try:
            pending = asyncio.get_running_loop().run_in_executor(
                self._worker,
                self._context.run,
                next,
                self._lines,
                None,
            )
            self._submitted = True
            line = await pending
        except BaseException:
            await self.aclose()
            raise
        if line is None:
            await self.aclose()
            raise StopAsyncIteration
        return line

    def _close_on_worker(self) -> None:
        try:
            self._lines.close()
        finally:
            _remove_staged_dump(self._directory)

    async def aclose(self) -> None:
        if self._closing is None:
            self._stopped.set()
            # Only the owner can finalize after a read has started. If the import
            # worker never accepted work, use the ordinary pool to remove the upload.
            executor = self._worker if self._submitted else None
            self._closing = asyncio.get_running_loop().run_in_executor(
                executor,
                self._context.run,
                self._close_on_worker,
            )
            self._worker.shutdown(wait=False, cancel_futures=not self._submitted)
        with anyio.CancelScope(shield=True):
            await asyncio.shield(self._closing)


class _MediaWikiResponse(StreamingResponse):
    """Own the staged file even when a disconnect prevents body iteration."""

    def __init__(self, body: _MediaWikiBody) -> None:
        self._body = body
        super().__init__(body, media_type="application/x-ndjson")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            version = tuple(map(int, scope.get("asgi", {}).get("spec_version", "2.0").split(".")))
            if scope["type"] != "http" or version < (2, 4):
                await super().__call__(scope, receive, send)
                return
            # On ASGI 2.4+ Starlette normally discovers disconnect on the next send. Counting
            # a large dump or a blocked send can otherwise keep this import running.
            with anyio.CancelScope() as disconnected:

                async def listen() -> None:
                    try:
                        await self.listen_for_disconnect(receive)
                    finally:
                        disconnected.cancel()

                listener = asyncio.create_task(listen())
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    listener.cancel()
                    with anyio.CancelScope(shield=True), contextlib.suppress(asyncio.CancelledError):
                        await listener
        finally:
            await self._body.aclose()


_T = TypeVar("_T")


async def _settle_file_io(operation: Awaitable[_T]) -> _T:
    """Finish submitted disk I/O before cancellation can close or remove its file."""
    pending = asyncio.ensure_future(operation)
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            await asyncio.gather(pending, return_exceptions=True)
        raise


def _check_dump_size(size: int) -> None:
    if size > MAX_MEDIAWIKI_FILE_SIZE_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File too large")


async def _save_staged_dump(upload: UploadFile, destination: Path) -> None:
    """Validate and copy an upload before giving the response ownership."""
    resources = contextlib.AsyncExitStack()
    try:
        try:
            output = await _settle_file_io(resources.enter_async_context(aiofiles.open(destination, "wb")))
            chunk = await upload.read(8192)
            if not chunk:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Dump file is empty.")
            _validate_dump_magic_bytes(chunk, upload.filename or destination.name)
            size = 0
            while chunk:
                size += len(chunk)
                _check_dump_size(size)
                await _settle_file_io(output.write(chunk))
                chunk = await upload.read(8192)
        finally:
            await _settle_file_io(resources.aclose())
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to save uploaded MediaWiki dump")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded file",
        ) from exc
    finally:
        with contextlib.suppress(Exception):
            await upload.close()


async def _process_mediawiki_dump(
    *,
    form_data: MediaWikiDumpOptionsForm,
    dump_file: UploadFile,
    store_to_db: bool,
    store_to_vector_db: bool,
    filter_item_results: bool,
    media_db: Any | None = None,
    vector_user_id: str | None = None,
    checkpoint_identity_scope: str | None = None,
) -> StreamingResponse:
    """Shared ingestion/processing helper."""
    namespaces = _parse_namespaces(form_data.namespaces_str)
    chunk_options_override = {"max_size": form_data.chunk_max_size}

    if _Media_Wiki.import_mediawiki_dump is None:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="MediaWiki processing module not loaded.",
        )

    if not dump_file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dump file has no filename.",
        )
    _validate_dump_filename(dump_file.filename)
    _validate_dump_content_type(dump_file.content_type)
    dump_file_size = getattr(dump_file, "size", None)
    if isinstance(dump_file_size, int):
        _check_dump_size(dump_file_size)

    prefix = "mediawiki_ingest_" if store_to_db or store_to_vector_db else "mediawiki_process_"
    with TempDirManager(prefix=prefix, cleanup=False) as temp_dir:
        temp_dir_path = Path(temp_dir)
        try:
            temp_file_path = temp_dir_path / sanitize_filename(dump_file.filename)
            await _save_staged_dump(dump_file, temp_file_path)
            stopped = Event()

            def stream_ingestion_results() -> Generator[str, None, None]:
                with contextlib.ExitStack() as resources:
                    if isinstance(media_db, MediaDbSession):
                        resources.enter_context(media_db.worker_connection_scope())
                    elif media_db is not None:
                        release = getattr(media_db, "release_context_connection", None)
                        if callable(release):
                            resources.callback(release)
                    media_writer = _api.get_media_repository(media_db) if media_db is not None else None
                    events = _Media_Wiki.import_mediawiki_dump(
                        file_path=str(temp_file_path),
                        wiki_name=form_data.wiki_name,
                        namespaces=namespaces,
                        skip_redirects=form_data.skip_redirects,
                        chunk_options_override=chunk_options_override,
                        store_to_db=store_to_db,
                        store_to_vector_db=store_to_vector_db,
                        api_name_vector_db=form_data.api_name_vector_db,
                        api_key_vector_db=form_data.api_key_vector_db,
                        allowed_dir=temp_dir_path,
                        media_writer=media_writer,
                        vector_user_id=vector_user_id,
                        checkpoint_identity_scope=checkpoint_identity_scope,
                        stop_requested=stopped.is_set,
                    )
                    close_events = getattr(events, "close", None)
                    if callable(close_events):
                        resources.callback(close_events)
                    for result_event in events:
                        if filter_item_results and result_event.get("type") == "item_result":
                            page_data = result_event.get("data", {})
                            try:
                                processed_page_model = ProcessedMediaWikiPage(**page_data)
                                yield json.dumps(processed_page_model.model_dump()) + "\n"
                            except ValidationError as ve:
                                logger.error(
                                    "Validation error for processed MediaWiki page '{}': {}",
                                    page_data.get("title", "Unknown"),
                                    ve.errors(),
                                )
                                error_output = {
                                    "type": "validation_error",
                                    "title": page_data.get("title", "Unknown"),
                                    "page_id": page_data.get("page_id"),
                                    "detail": ve.errors(),
                                }
                                yield json.dumps(error_output) + "\n"
                        else:
                            yield json.dumps(result_event) + "\n"

            return _MediaWikiResponse(_MediaWikiBody(stream_ingestion_results(), temp_dir_path, stopped))
        except BaseException:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(_remove_staged_dump, temp_dir_path)
            raise


@router.post(
    "/mediawiki/ingest-dump",
    summary="Ingest and process a MediaWiki XML dump, storing results to database and vector store.",
    tags=["MediaWiki Processing"],
    dependencies=[
        *media_create_dependencies(),
        Depends(guard_backpressure_and_quota),
        Depends(guard_storage_quota),
    ],
    response_class=StreamingResponse,
    responses={
        status.HTTP_200_OK: {
            "description": "NDJSON stream of MediaWiki ingest events",
            "content": {"application/x-ndjson": {}},
        },
    },
)
async def ingest_mediawiki_dump_endpoint(
    form_data: MediaWikiDumpOptionsForm = Depends(get_mediawiki_form_data),
    dump_file: UploadFile = File(
        ...,
        description="MediaWiki XML dump file (.xml, .xml.bz2, .xml.gz).",
    ),
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> StreamingResponse:
    """
    MediaWiki ingest endpoint (streaming).

    Streams ingestion events while processing a MediaWiki XML dump and
    persisting results to the primary database and vector store.
    """
    return await _process_mediawiki_dump(
        form_data=form_data,
        dump_file=dump_file,
        store_to_db=True,
        store_to_vector_db=True,
        filter_item_results=False,
        media_db=db,
        vector_user_id=current_user.id_str,
        checkpoint_identity_scope=_build_mediawiki_checkpoint_scope(
            user_id=current_user.id_str,
            media_db=db,
        ),
    )


@router.post(
    "/mediawiki/process-dump",
    summary="Process a MediaWiki XML dump and return structured content without database storage.",
    tags=["MediaWiki Processing"],
    dependencies=[
        *media_create_dependencies(),
        Depends(guard_backpressure_and_quota),
        Depends(guard_storage_quota),
    ],
    response_class=StreamingResponse,
    responses={
        status.HTTP_200_OK: {
            "description": "NDJSON stream of processed MediaWiki pages",
            "content": {"application/x-ndjson": {}},
        },
    },
)
async def process_mediawiki_dump_ephemeral_endpoint(
    form_data: MediaWikiDumpOptionsForm = Depends(get_mediawiki_form_data),
    dump_file: UploadFile = File(
        ...,
        description="MediaWiki XML dump file (.xml, .xml.bz2, .xml.gz).",
    ),
) -> StreamingResponse:
    """
    MediaWiki processing endpoint (ephemeral, streaming).

    Streams processed items from a MediaWiki XML dump without saving to the
    main database or vector store. Each line in the response is a JSON object.
    """
    return await _process_mediawiki_dump(
        form_data=form_data,
        dump_file=dump_file,
        store_to_db=False,
        store_to_vector_db=False,
        filter_item_results=True,
    )


__all__ = ["router"]
