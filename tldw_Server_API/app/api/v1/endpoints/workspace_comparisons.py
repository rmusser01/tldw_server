"""Private comparisons of selected workspace sources, for their signed-in owner (ADR-360)."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from fastapi import APIRouter, Depends, Query

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    User,
    get_request_user,
    require_expected_user,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import get_job_manager
from tldw_Server_API.app.api.v1.schemas.workspace_claim_ledger import CanonicalID, Revision
from tldw_Server_API.app.api.v1.schemas.workspace_comparisons import Correction, Selection, Submission
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.operations.contracts import IdempotentOperationUnavailableError
from tldw_Server_API.app.core.Research_Workspace import comparison_jobs
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import InvalidReview, ReviewConflict, ReviewUnavailable
from tldw_Server_API.app.core.Research_Workspace.claim_recheck_jobs import JobsUnavailable, QuotaExceeded
from tldw_Server_API.app.core.Research_Workspace.comparison_evidence import present, preview, resolve_selection
from tldw_Server_API.app.core.Research_Workspace.disagreements import Scope
from tldw_Server_API.app.core.Research_Workspace.structured_drafts import Asked, Version

from .workspace_claim_ledger import LedgerRoute


class ComparisonRoute(LedgerRoute):
    """The ledger's private responses with this feature's wording."""

    refusals = {
        ReviewUnavailable: (404, "Comparison unavailable"),
        ReviewConflict: (409, "Review the latest version and sources."),
        InvalidReview: (422, "Invalid comparison request."),
        QuotaExceeded: (429, "Another comparison is still running, or your quota is used up."),
        IdempotentOperationUnavailableError: (503, "Comparisons cannot start right now."),
        JobsUnavailable: (503, "Comparisons cannot start right now."),
    }


router = APIRouter(
    prefix="/{workspace_id}/comparisons",
    route_class=ComparisonRoute,
    dependencies=[
        Depends(require_expected_user),
        Depends(RequirePermission(MEDIA_READ)),
        Depends(comparison_jobs.require_enabled),
    ],
)
_READ = [Depends(WORKSPACES_READ_RATE_LIMIT)]
_WRITE = [Depends(WORKSPACES_WRITE_RATE_LIMIT)]


def _library(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user), user: User = Depends(get_request_user)
) -> CharactersRAGDB:
    """The library that belongs to the signed-in account."""
    from .workspaces import _require_artifact_owner

    _require_artifact_owner(db, user)
    return db


def _outline(asked: Asked, state: str) -> dict:
    """What the owner typed and chose. It stays readable when the result does not."""
    return {
        "comparison_id": asked.comparison_id,
        "revision": asked.revision,
        "state": state,
        "question": asked.request.question,
        "scope": asdict(asked.request.scope),
        "source_ids": list(asked.request.source_ids),
    }


@router.post("/preflight", dependencies=_WRITE)
def preview_comparison(
    workspace_id: str,
    command: Selection,
    db: CharactersRAGDB = Depends(_library),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Show what a run would read and cost, without calling a model or saving anything."""
    return preview(resolve_selection(db, media, workspace_id, tuple(command.source_ids)))


@router.post("", dependencies=_WRITE, status_code=202)
def request_comparison(
    workspace_id: str,
    command: Submission,
    db: CharactersRAGDB = Depends(_library),
    media: Any = Depends(get_media_db_for_user),
    jobs: Any = Depends(get_job_manager),
) -> dict:
    """Start or recover one run with an exact operation ID."""
    target = command.target
    return comparison_jobs.submit(
        workspace_id,
        command.question,
        Scope(**command.scope.model_dump()),
        tuple(command.source_ids),
        command.selection_fingerprint,
        command.operation_id,
        Version(workspace_id, target.comparison_id, target.expected_revision) if target else None,
        jobs,
        db,
        media,
    )


def _run(workspace_id: str, operation_id: CanonicalID, db: CharactersRAGDB = Depends(_library)) -> Any:
    op = db.workspace_store.comparisons.lookup(workspace_id, operation_id)
    if not op:
        raise ReviewUnavailable
    return op


@router.get("/operations/{operation_id}", dependencies=_READ)
def comparison_run_status(
    op: Any = Depends(_run), db: CharactersRAGDB = Depends(_library), jobs: Any = Depends(get_job_manager)
) -> dict:
    """Observe one run. Only installed means there is a new version to open."""
    return comparison_jobs.status(op, jobs, db)


@router.delete("/operations/{operation_id}", dependencies=_WRITE)
def cancel_comparison_run(
    op: Any = Depends(_run), db: CharactersRAGDB = Depends(_library), jobs: Any = Depends(get_job_manager)
) -> dict:
    """Cancel a run that is not installed yet. The earlier version stays as it is."""
    return comparison_jobs.cancel(op, jobs, db)


@router.get("", dependencies=_READ)
def list_comparisons(
    workspace_id: str,
    offset: int = Query(default=0, ge=0, le=2**31 - 1),
    limit: int = Query(default=50, ge=1, le=100),
    db: CharactersRAGDB = Depends(_library),
) -> dict:
    """List what the owner asked. Nothing here comes from a source."""
    rows = db.workspace_store.comparisons.summaries(workspace_id, offset=offset, limit=limit + 1)
    return {
        "comparisons": [
            {
                "comparison_id": row.comparison_id,
                "revision": row.revision,
                "state": row.state,
                "question": row.request.question,
                "source_count": len(row.request.source_ids),
                "pending_operation_id": row.pending_operation_id,
            }
            for row in rows[:limit]
        ],
        "has_more": len(rows) > limit,
    }


@router.get("/{comparison_id}", dependencies=_READ)
def open_comparison(
    workspace_id: str,
    comparison_id: CanonicalID,
    db: CharactersRAGDB = Depends(_library),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Open the latest version. Any changed source hides everything that was taken from the sources."""
    store = db.workspace_store.comparisons
    asked = store.asked(workspace_id, comparison_id)
    if asked.state != "ready":
        return _outline(asked, asked.state)
    try:
        selection = resolve_selection(db, media, workspace_id, asked.request.source_ids)
        draft = store.read(workspace_id, comparison_id, selection.manifest)
        shown = present(draft, selection)
    except (ReviewConflict, ReviewUnavailable):
        # Ask again, so a comparison deleted meanwhile is gone instead of stale.
        return _outline(store.asked(workspace_id, comparison_id), "stale")
    # A new run may have been installed since the first look, so show the question these findings answer.
    asked = replace(asked, revision=draft.revision, request=draft.machine.request)
    return {**_outline(asked, "outdated" if draft.outdated else "current"), **shown}


def _sources(db: CharactersRAGDB, media: Any, workspace_id: str, comparison_id: str) -> Any:
    """Resolve the comparison's own sources again before showing or changing anything taken from them."""
    asked = db.workspace_store.comparisons.asked(workspace_id, comparison_id)
    return resolve_selection(db, media, workspace_id, asked.request.source_ids).manifest


@router.post("/{comparison_id}/edits", dependencies=_WRITE)
def correct_comparison(
    workspace_id: str,
    comparison_id: CanonicalID,
    command: Correction,
    db: CharactersRAGDB = Depends(_library),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Record one correction beside the machine's result."""
    current = _sources(db, media, workspace_id, comparison_id)
    base = Version(workspace_id, comparison_id, command.expected_revision)
    return asdict(db.workspace_store.comparisons.apply(base, command.edit, current))


@router.get("/{comparison_id}/history", dependencies=_READ)
def comparison_history(
    workspace_id: str,
    comparison_id: CanonicalID,
    after: Revision = 0,
    limit: int = Query(default=50, ge=1, le=100),
    db: CharactersRAGDB = Depends(_library),
    media: Any = Depends(get_media_db_for_user),
) -> dict:
    """Page the current run's corrections in revision order, under the same checks as opening it."""
    current = _sources(db, media, workspace_id, comparison_id)
    events = db.workspace_store.comparisons.history(workspace_id, comparison_id, current)
    later = [event for event in events if event["revision"] > after]
    return {"events": later[:limit], "has_more": len(later) > limit}


@router.delete("/{comparison_id}", dependencies=_WRITE)
def delete_comparison(
    workspace_id: str,
    comparison_id: CanonicalID,
    expected_revision: Revision,
    operation_id: CanonicalID,
    db: CharactersRAGDB = Depends(_library),
    jobs: Any = Depends(get_job_manager),
) -> dict:
    """Erase the comparison and stop its pending runs. This cannot be undone."""
    base = Version(workspace_id, comparison_id, expected_revision)
    comparison_jobs.stop(db.workspace_store.comparisons.delete(base, operation_id), jobs, db)
    return {"comparison_id": comparison_id, "state": "deleted"}
