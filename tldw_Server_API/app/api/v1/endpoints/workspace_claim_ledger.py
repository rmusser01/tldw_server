"""Authenticated Claim Ledger owner actions on native saved Studio tables."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Annotated, Any, ClassVar

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    User,
    get_request_user,
    require_expected_user,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import get_job_manager
from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesPublicationRoute
from tldw_Server_API.app.api.v1.schemas.workspace_claim_ledger import (
    CanonicalID,
    Command,
    Decision,
    Enrollment,
    Recheck,
    WorksheetQuery,
)
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ
from tldw_Server_API.app.core.DB_Management.chacha.workspace_claim_rechecks import RecheckStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.operations.contracts import IdempotentOperationUnavailableError
from tldw_Server_API.app.core.Research_Workspace import claim_evidence, claim_recheck_jobs
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
    CannotCheck,
    Head,
    InvalidReview,
    ReviewConflict,
    ReviewUnavailable,
)
from tldw_Server_API.app.core.Workspaces import claim_worksheet


class LedgerRoute(NotesPublicationRoute):
    """Never cache private responses or expose a foreign card or raw provider failure."""

    refusals: ClassVar[dict[type[Exception], tuple[int, str]]] = {
        ReviewUnavailable: (404, "Claim Ledger unavailable"),
        ReviewConflict: (409, "Review the latest saved version and evidence."),
        InvalidReview: (422, "Invalid review or recheck scope."),
        claim_recheck_jobs.QuotaExceeded: (429, "Recheck quota exceeded."),
        IdempotentOperationUnavailableError: (503, "Recheck admission unavailable."),
        claim_recheck_jobs.JobsUnavailable: (503, "Recheck admission unavailable."),
    }

    def get_route_handler(self):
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


router = APIRouter(
    prefix="/{workspace_id}/artifacts/{artifact_id}/ledger",
    route_class=LedgerRoute,
    dependencies=[
        Depends(require_expected_user),
        Depends(RequirePermission(MEDIA_READ)),
        Depends(claim_recheck_jobs.require_enabled),
    ],
)
_READ = [Depends(WORKSPACES_READ_RATE_LIMIT)]
_WRITE = [Depends(WORKSPACES_WRITE_RATE_LIMIT)]


@dataclass
class Owner:
    """Request-local native owner binding. Resolve evidence only after checking the card."""

    db: CharactersRAGDB
    workspace: str
    artifact: str

    def head(self) -> Head:
        head: Head | None = self.db.workspace_store.claim_reviews.head(self.workspace, self.artifact)
        if not head:
            raise ReviewUnavailable
        return head

    def expected(self, command: Command | WorksheetQuery) -> Head:
        head = self.head()
        if head.artifact_version_id != command.artifact_version_id or head.ledger_id != command.ledger_id:
            raise ReviewConflict
        return replace(head, revision=command.expected_ledger_revision, run_id=command.run_id)


def _owner(
    workspace_id: str,
    artifact_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    user: User = Depends(get_request_user),
) -> Owner:
    from .workspaces import _require_artifact_owner

    _require_artifact_owner(db, user)
    return Owner(db, workspace_id, artifact_id)


def _view(head: Head) -> dict:
    return {
        "artifact_version_id": head.artifact_version_id,
        "ledger_id": head.ledger_id,
        "run_id": head.run_id,
        "revision": head.revision,
    }


@router.get("", dependencies=_READ)
def get_claim_ledger(
    artifact_version_id: str = Query(min_length=1, max_length=512),
    owner: Owner = Depends(_owner),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Inspect the live owner version without enrolling, running a model or starting a job."""
    store = owner.db.workspace_store.claim_reviews
    head = store.head(owner.workspace, owner.artifact)
    if not head:
        card = owner.db.workspace_store.get_workspace_artifact(owner.workspace, owner.artifact)
        if not card or card["artifact_version_id"] != artifact_version_id:
            raise ReviewConflict
        return {"state": "uninitialized", "artifact_version_id": artifact_version_id, "occurrences": []}
    if head.artifact_version_id != artifact_version_id:
        raise ReviewConflict
    if not head.run_id:
        return {**_view(head), "state": "pending", "occurrences": []}
    try:
        evidence = claim_evidence.resolve(owner.db, media, head)
        rows = store.occurrences(head, current=evidence.inputs)
        items = [evidence.present(row) for row in rows]
    except CannotCheck as exc:
        # A recheck cannot help here. The owner has to change the selection or the table first.
        return {**_view(head), "state": "stale", "reason": exc.code, "occurrences": []}
    except (ReviewConflict, ReviewUnavailable):
        return {**_view(head), "state": "stale", "reason": None, "occurrences": []}
    return {
        **_view(head),
        "state": "current",
        "occurrences": items,
        "expected_units": len(items),
        "checked_units": sum(not r["issues"] for r in items),
    }


def _render_worksheet(owner: Owner, media: Any, query: WorksheetQuery) -> tuple[Head, Response]:
    """Buffer the bounded output so no bytes escape on a conflict or access change."""
    head = owner.expected(query)
    sheet = claim_worksheet.project(owner.db, media, head)
    return head, Response(
        content=claim_worksheet.render(sheet, query.format),
        media_type=claim_worksheet.CONTENT_TYPES[query.format],
        headers={
            "Content-Disposition": f'attachment; filename="claim-worksheet.{query.format}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


def _revalidate_worksheet(owner: Owner, media: Any, head: Head) -> None:
    """Check even uncited selected sources and concurrent changes to the native head."""
    fresh = claim_evidence.resolve(owner.db, media, head)
    owner.db.workspace_store.claim_reviews.occurrences(head, current=fresh.inputs)


@router.get("/worksheet", dependencies=_READ, response_class=Response)
async def export_claim_worksheet(
    query: Annotated[WorksheetQuery, Query()],
    owner: Owner = Depends(_owner),
    media: Any = Depends(get_media_db_for_user),
) -> Response:
    """Download a private worksheet without creating an artifact export or authorizing publication."""
    head, response = await run_in_threadpool(_render_worksheet, owner, media, query)
    await run_in_threadpool(_revalidate_worksheet, owner, media, head)
    if not await claim_evidence.owner_can_read(int(head.owner_id)):
        raise HTTPException(status_code=403, detail="Claim Ledger unavailable")
    return response


@router.post("", dependencies=_WRITE)
def enroll_claim_ledger(command: Enrollment, owner: Owner = Depends(_owner)) -> dict:
    """Create or return the server identity for this saved card."""
    return _view(
        owner.db.workspace_store.claim_reviews.enroll(owner.workspace, owner.artifact, command.artifact_version_id)
    )


@router.post("/rechecks", dependencies=_WRITE, status_code=202)
def recheck_claim_ledger(
    command: Recheck,
    owner: Owner = Depends(_owner),
    media: Any = Depends(get_media_db_for_user),
    jobs: Any = Depends(get_job_manager),
) -> dict:
    """Request or recover one owner-scoped recheck with an exact operation ID."""
    return claim_recheck_jobs.submit(
        owner.expected(command), command.operation_id, tuple(command.occurrence_ids), jobs, owner.db, media
    )


@router.get("/rechecks/{operation_id}", dependencies=_READ)
def claim_recheck_status(
    operation_id: CanonicalID,
    ledger_id: CanonicalID,
    owner: Owner = Depends(_owner),
    jobs: Any = Depends(get_job_manager),
) -> dict:
    """Observe installation separately from the execution status."""
    head = owner.head()
    if head.ledger_id != ledger_id:
        raise ReviewUnavailable
    op = RecheckStore(owner.db).lookup(ledger_id, operation_id, expected=head)
    if not op:
        raise ReviewUnavailable
    return claim_recheck_jobs.status(op, jobs)


@router.post("/{occurrence_id}/decisions", dependencies=_WRITE)
def decide_claim(
    occurrence_id: CanonicalID,
    command: Decision,
    owner: Owner = Depends(_owner),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Record a human action without changing the original machine verdict."""
    base = owner.expected(command)
    evidence = claim_evidence.resolve(owner.db, media, base)
    event = owner.db.workspace_store.claim_reviews.decide(
        base,
        occurrence_id,
        current=evidence.inputs,
        action=command.action,
        reason=command.reason,
        operation_id=command.operation_id,
        expected_review_version=command.expected_review_version,
    )
    return {"event_id": event, **_view(owner.head())}


@router.get("/{occurrence_id}/history", dependencies=_READ)
def claim_review_history(
    occurrence_id: CanonicalID,
    ledger_id: CanonicalID,
    run_id: CanonicalID,
    artifact_version_id: str,
    after: int = Query(default=0, ge=0, le=2**63 - 1),
    owner: Owner = Depends(_owner),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Return one page of original owner actions subject to current evidence access."""
    head = owner.head()
    if head.ledger_id != ledger_id or head.artifact_version_id != artifact_version_id:
        raise ReviewConflict
    evidence = claim_evidence.resolve(owner.db, media, head)
    events = owner.db.workspace_store.claim_reviews.history(
        replace(head, run_id=run_id), occurrence_id, current=evidence.inputs, after=after
    )
    return {"events": events}
