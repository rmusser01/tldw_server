"""What the private owner routes under a workspace share: the owner check and private responses."""

from __future__ import annotations

from typing import ClassVar

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesPublicationRoute
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import CannotCheck


def owned_library(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user), user: User = Depends(get_request_user)
) -> CharactersRAGDB:
    """The library that belongs to the signed-in account. Anyone else is refused."""
    if str(user.id) != db.owner_user_id:
        raise HTTPException(status_code=403, detail="Workspace owner required")
    return db


class PrivateOwnerRoute(NotesPublicationRoute):
    """Never cache private responses or expose a foreign card or raw provider failure."""

    refusals: ClassVar[dict[type[Exception], tuple[int, str]]] = {}

    def get_route_handler(self):
        """Answer the listed refusals with their fixed wording and mark every response private."""
        handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                response = await handler(request)
            except tuple(self.refusals) as exc:
                status, detail = next(answer for kind, answer in self.refusals.items() if isinstance(exc, kind))
                code = exc.code if isinstance(exc, CannotCheck) else None
                response = JSONResponse({"detail": detail, **({"code": code} if code else {})}, status)
            response.headers["Cache-Control"] = "private, no-store"
            return response

        return handle
