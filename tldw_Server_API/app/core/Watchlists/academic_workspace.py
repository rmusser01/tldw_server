"""Publish a confirmed Radar selection to the owner's private Research Workspace."""

from __future__ import annotations

import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote
from uuid import uuid4

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo, share_token_expiry
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.media_db.api import get_document_version
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import require_media_database_like
from tldw_Server_API.app.core.DB_Management.research_radar_sources import lock_personal_media, source_slot
from tldw_Server_API.app.core.Workspaces.job_status import list_recent_workspace_source_ingest_jobs
from tldw_Server_API.app.core.Workspaces.source_jobs import enqueue_workspace_source_ingest_job
from tldw_Server_API.app.core.Workspaces.status_projection import build_source_status_projection

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
    from tldw_Server_API.app.core.Jobs.manager import JobManager


@dataclass(frozen=True)
class WorkspaceAttachment:
    """Membership and live readiness are independent of the Media import receipt."""

    source_id: str
    existing: bool
    state: Literal["ready", "processing", "failed"]


async def workspace_private(owner_id: str, workspace_id: str) -> bool:
    """Reject active team, organization or link shares, including unredeemed links."""
    try:
        repo = SharedWorkspaceRepo(db_pool=await get_db_pool())
        if await repo.list_shares_for_workspace(workspace_id, int(owner_id)):
            return False
        for token in await repo.list_tokens_for_user(int(owner_id)):
            if token["resource_type"] != "workspace" or token["resource_id"] != workspace_id or token.get("revoked_at"):
                continue
            expires = share_token_expiry(token.get("expires_at"))
            if expires is None or expires > datetime.now(timezone.utc):
                return False
    except (
        DatabaseError,
        asyncpg.PostgresError,
        sqlite3.Error,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
    ) as exc:
        logger.warning("Could not establish private Workspace access ({})", type(exc).__name__)
        return False
    return True


def workspace_available(chacha_db: CharactersRAGDB, workspace_id: str, *, owner_id: str, conn: Any = None) -> bool:
    """Require a visible, active Research destination, locking it during publication."""
    if chacha_db.client_id != owner_id:
        return False
    workspace = chacha_db.workspace_store.get_workspace(workspace_id, conn=conn, for_update=conn is not None)
    return bool(
        workspace
        and workspace["client_id"] == owner_id
        and workspace["workspace_profile"] == "research"
        and not workspace["archived"]
        and not workspace["native_chat_admission_closed"]
    )


def _source_type(media_type: str) -> str:
    """Use the existing Media picker categories, never assume every import is a PDF."""
    value = media_type.lower()
    for category in ("pdf", "video", "audio"):
        if category in value:
            return category
    if "web" in value or "url" in value:
        return "website"
    return "text" if "text" in value else "document"


def _register_source(
    chacha_db: CharactersRAGDB,
    media_db: MediaDbLike,
    *,
    owner_id: str,
    workspace_id: str,
    media_id: int,
    match_id: str,
    observation_id: str,
    version_number: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Serialize with source edits, preserving any existing link, review and selection."""
    if media_db.client_id != owner_id:
        raise PermissionError("media_unavailable")
    store = chacha_db.workspace_store
    # Follow Research source exchange's Media → Workspace lock order. No network
    # request, download or job dispatch runs inside these transactions.
    with media_db.transaction(), chacha_db.transaction() as conn:
        media = lock_personal_media(media_db, media_id, owner_id)
        if version_number is not None:
            current = get_document_version(media_db, media_id, include_content=False)
            if not current or current["version_number"] != version_number:
                raise PermissionError("media_version_changed")
        if not workspace_available(chacha_db, workspace_id, owner_id=owner_id, conn=conn):
            raise PermissionError("workspace_unavailable")
        source, position = source_slot(conn, workspace_id, media_id)
        existing = source is not None
        if source is None:
            source = store.add_workspace_source(
                workspace_id,
                {
                    "id": str(uuid4()),
                    "media_id": media_id,
                    "title": media["title"],
                    "source_type": _source_type(media["type"]),
                    "position": position,
                    "url": media["url"],
                },
            )
            match_path = "/api/v1/watchlists/academic/matches/" + quote(match_id, safe="")
            store.record_workspace_activity_event(
                workspace_id,
                {
                    "category": "source",
                    "event_type": "research_radar.source_added",
                    "resource_type": "workspace_source",
                    "resource_id": source["id"],
                    "metadata": {
                        "match_id": match_id,
                        "observation_id": observation_id,
                        "href": f"{match_path}/observations/{quote(observation_id, safe='')}",
                    },
                },
                user_id=owner_id,
                return_row=False,
            )
    return source, existing


def attach_workspace_media(
    chacha_db: CharactersRAGDB,
    media_db: MediaDbLike | MediaDbSession,
    *,
    owner_id: str,
    workspace_id: str,
    media_id: int,
    match_id: str,
    observation_id: str,
    version_number: int | None = None,
    jm: JobManager | None = None,
) -> WorkspaceAttachment:
    """Isolate off-thread checkouts and return current readiness even on a replay."""
    worker = (
        media_db.worker_connection_scope()
        if isinstance(media_db, MediaDbSession) and media_db.can_offload_read()
        else nullcontext()
    )
    with worker, chacha_operation(independent=True):
        source, existing = _register_source(
            chacha_db,
            require_media_database_like(media_db, error_message="Missing Media handle"),
            owner_id=owner_id,
            workspace_id=workspace_id,
            media_id=media_id,
            match_id=match_id,
            observation_id=observation_id,
            version_number=version_number,
        )
        if not existing:
            enqueue_workspace_source_ingest_job(jm=jm, owner_user_id=owner_id, workspace_id=workspace_id, src=source)
        status = build_source_status_projection(
            workspace_id=workspace_id,
            sources=[source],
            media_db=media_db,
            jobs=list_recent_workspace_source_ingest_jobs(jm, owner_user_id=owner_id),
        )["sources"][0]
    state: Literal["ready", "processing", "failed"] = "processing"
    if status["state"] in {"queryable", "partially_queryable"}:
        state = "ready"
    elif status["state"] in {"failed", "missing_media", "blocked_by_permissions"}:
        state = "failed"
    return WorkspaceAttachment(source["id"], existing, state)
