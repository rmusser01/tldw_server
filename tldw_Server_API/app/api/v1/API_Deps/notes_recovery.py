"""Owner-wide Notes recovery admission before product DB access and HTTP publication."""

from fastapi import Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.types import Message, Receive, Scope, Send

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
    NotesDeletionCleanupPending,
    publication_pins,
    require_owner_notes_reads,
    verify_publication,
)
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

_SCOPE_KEY = "tldw.notes.recovery_owner"


def _detail(error: LedgerUnavailable) -> dict[str, str]:
    pending = isinstance(error, NotesDeletionCleanupPending)
    return {
        "error_code": "notes_purge_cleanup_pending" if pending else "notes_purge_recovery_unavailable",
        "message": "Notes are paused pending cleanup." if pending else "Notes are paused for recovery.",
    }


def require_product_notes_admission(request: Request, user=Depends(get_request_user)) -> None:
    """Run as a route dependency before any Notes product database or service is resolved."""
    owner_id = getattr(user, "id_str", "") or str(getattr(user, "id", "") or "") or user.username
    try:
        if require_owner_notes_reads(owner_id):
            request.scope[_SCOPE_KEY] = owner_id
            note_id = request.path_params.get("note_id")
            if note_id and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import _product_for

                product = _product_for(owner_id)
                if product.get_connection().execute(
                    "SELECT 1 FROM notes_purged_identities WHERE owner_user_id=? AND note_id=?", (owner_id, note_id)
                ).fetchone():
                    raise HTTPException(status_code=409, detail={"error_code": "note_purged", "message": "Note was permanently deleted."})
            # Force FileResponse through the verified body sender instead of handing an
            # open file or path to the transport after the final application-level check.
            extensions = request.scope.get("extensions", {})
            request.scope["extensions"] = {
                k: v for k, v in extensions.items() if k not in {"http.response.pathsend", "http.response.zerocopysend"}
            }
    except LedgerUnavailable as error:
        raise HTTPException(status_code=503, detail=_detail(error)) from error


class NotesPublicationRoute(APIRoute):
    """Transfer content only under the validated deletion authority used to read it."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.name in {"preview_notes_purge", "commit_notes_purge", "notes_purge_barriers",
                         "acknowledge_notes_purge", "notes_purge_status"}:
            await super().handle(scope, receive, send)
            return
        pins: dict = {}
        token = publication_pins.set(pins)
        started = False

        async def publish(message: Message) -> None:
            nonlocal started
            if pins and (message["type"] == "http.response.start" or message.get("body")):
                await run_in_threadpool(verify_publication, pins)
            await send(message)
            if message["type"] == "http.response.start":
                started = True

        try:
            await super().handle(scope, receive, publish)
        except LedgerUnavailable as error:
            if started:
                raise
            await JSONResponse({"detail": _detail(error)}, status_code=503)(scope, receive, send)
        finally:
            publication_pins.reset(token)


class NotesRecoveryRoute(NotesPublicationRoute):
    """Recheck enrolled responses before headers and each nonempty body, including file streams."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = False

        async def checked_send(message: Message) -> None:
            nonlocal started
            owner_id = scope.get(_SCOPE_KEY)
            if owner_id and (message["type"] == "http.response.start" or message.get("body")):
                # A marker can disappear after admission during a home/config restore. It cannot
                # turn this already protected response into an unprotected response.
                if not await run_in_threadpool(require_owner_notes_reads, owner_id):
                    raise LedgerUnavailable("Previously enrolled Notes owner lost recovery state")
            await send(message)
            if message["type"] == "http.response.start":
                started = True

        try:
            await super().handle(scope, receive, checked_send)
        except LedgerUnavailable as error:
            if started:
                # HTTP cannot replace headers after streaming began. Abort before sending this chunk.
                raise
            await JSONResponse({"detail": _detail(error)}, status_code=503)(scope, receive, send)
