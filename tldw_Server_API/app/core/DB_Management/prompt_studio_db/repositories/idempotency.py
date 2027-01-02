"""Atomic Prompt Studio creates for owner- and project-scoped request keys."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories._common import DB_ERRORS
from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError, DatabaseError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase

Entity = Literal["project", "prompt", "optimization"]


class IdempotencyConflict(ConflictError):
    """A stored receipt cannot safely represent this request."""


@dataclass(frozen=True)
class Admission:
    """The committed entity, including its Jobs receipt where applicable."""

    record: dict[str, Any]
    replay: bool = False
    job_id: str | None = None
    legacy: bool = False


def _scope(entity: Entity, project_id: int | None) -> str:
    if entity == "project":
        return entity
    if project_id is None:
        raise ValueError("A project scope is required")
    # Scope the operation, never the client key. A client key may contain any prefix.
    return f"{entity}:{project_id}"


def _replay(
    db: PromptStudioDatabase,
    entity: Entity,
    project_id: int | None,
    actor: str,
    key: str,
) -> Admission | None:
    scope = _scope(entity, project_id)
    identifier = db.lookup_idempotency(scope, key, actor)
    legacy = identifier is None and scope != entity
    if legacy:
        identifier = db.lookup_idempotency(entity, key, actor)
    if identifier is None:
        return None
    if entity == "project":
        record = db.get_project(identifier)
    elif entity == "prompt":
        # An old key carries no project ID. A soft-deleted prompt can
        # identify its original project, but must never be replayed.
        record = db.get_prompt(identifier, include_deleted=legacy)
    else:
        record = db.get_optimization(identifier)
    if not record:
        raise IdempotencyConflict("Mapped resource no longer available")
    if entity == "project":
        if str(record.get("user_id")) != actor:
            raise IdempotencyConflict("Mapped owner changed")
    elif record.get("project_id") != project_id:
        if legacy:
            # Pre-scope mappings only apply to their original project.
            return None
        raise IdempotencyConflict("Mapped project changed")
    if record.get("deleted"):
        raise IdempotencyConflict("Mapped resource no longer available")
    job_id = None
    if entity == "optimization" and not legacy:
        row = db._execute(
            "SELECT dispatch_job_id FROM prompt_studio_optimizations WHERE id = ? AND project_id = ?",
            (identifier, project_id),
        ).fetchone()
        if not row:
            raise IdempotencyConflict("Mapped optimization unavailable")
        job_id = row[0]
    return Admission(record, replay=True, job_id=job_id, legacy=legacy)


def check_bootstrap_key(db: PromptStudioDatabase, project_id: int, actor: str, key: str) -> None:
    """Reject an ordinary launch key under the bootstrap selection's project lock."""
    if _replay(db, "optimization", project_id, actor, key):
        raise IdempotencyConflict("Optimization strategy changed")


def create_once(
    db: PromptStudioDatabase,
    entity: Entity,
    *,
    key: str | None,
    actor: str,
    create: Callable[[], dict[str, Any]],
    project_id: int | None = None,
) -> Admission:
    """Serialize before lookup. Nested repository writes use the session's savepoints."""
    if not key:
        return Admission(create())
    scope = _scope(entity, project_id)
    try:
        with db._write_lock, db.transaction() as conn:
            # SQLite already owns the writer lock (BEGIN IMMEDIATE). PostgreSQL
            # must also protect absent mappings across independent DB sessions.
            if db.backend_type == BackendType.POSTGRESQL:
                if entity == "optimization":
                    # Share the existing bootstrap selection fence across strategies.
                    conn.execute(
                        "SELECT id FROM prompt_studio_projects WHERE id = ? FOR UPDATE", (project_id,)
                    ).fetchone()
                else:
                    conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(?), hashtext(?))",
                        (f"prompt_studio:{scope}:{actor}", key),
                    ).fetchone()
            if (
                entity == "optimization"
                and conn.execute(
                    "SELECT 1 FROM prompt_studio_optimizations WHERE project_id = ? AND launch_actor = ? AND launch_key = ?",
                    (project_id, actor, key),
                ).fetchone()
            ):
                raise IdempotencyConflict("Optimization strategy changed")
            existing = _replay(db, entity, project_id, actor, key)
            if existing:
                return existing
            record = create()
            if not record or not record.get("id"):
                raise DatabaseError("Missing Prompt Studio create result")
            db.record_idempotency(scope, key, int(record["id"]), actor)
            return Admission(record)
    except DB_ERRORS as exc:
        raise DatabaseError("Prompt Studio admission failed") from exc
