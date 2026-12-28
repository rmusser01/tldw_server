"""Deliver durable Workflow continuations for approved research checkpoints."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.DB_Manager import create_workflows_database
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows.engine import ReservedResearchStep, WorkflowEngine


def _build_workflows_db() -> WorkflowsDatabase:
    return create_workflows_database()


def _coerce_wait_payload(raw_payload: Any) -> dict[str, Any]:
    if isinstance(raw_payload, dict):
        return raw_payload
    if isinstance(raw_payload, str):
        try:
            decoded = json.loads(raw_payload)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


async def _schedule_resume(*, engine: WorkflowEngine, link: dict, step_run_id: str) -> bool:
    """Only the consumer of this exact queued step may continue the workflow."""
    reserved = ReservedResearchStep(link, step_run_id)
    await engine.continue_run(
        link["workflow_run_id"],
        after_step_id=link["step_id"],
        next_step_id=link["step_id"],
        last_outputs=_coerce_wait_payload(link["wait_payload_json"]),
        reserved_step=reserved,
    )
    return reserved.attempt_id is not None


def _approved_checkpoint(link: dict) -> bool:
    """Historical intents predate owner-scoped notifications. Verify recovery against the source."""
    owner = str(link["owner_user_id"])
    source = ResearchSessionsDB.for_user(owner)
    session = source.get_session(link["research_run_id"])
    if session is None or session.owner_user_id != owner:
        return False
    checkpoint = source.get_checkpoint(link["checkpoint_id"])
    return bool(
        checkpoint
        and checkpoint.session_id == session.id
        and (not link["checkpoint_type"] or checkpoint.checkpoint_type == link["checkpoint_type"])
        and checkpoint.status == "resolved"
        and checkpoint.resolution in ("approved", "patched")
    )


_background_deliveries: set[asyncio.Task] = set()


def _close_workflows_db(db: WorkflowsDatabase) -> None:
    # The factory borrows the shared PostgreSQL content backend; SQLite handles are per call.
    if db.backend is None:
        db.close()


async def _deliver(link: dict, *, verify_source: bool, db: WorkflowsDatabase | None = None) -> bool:
    owns_db = db is None
    try:
        if verify_source and not await asyncio.to_thread(_approved_checkpoint, link):
            return False
        if db is None:
            db = await asyncio.to_thread(_build_workflows_db)
        step_run_id = await asyncio.to_thread(db.reserve_research_wait_step, link, source_approved=verify_source)
        if step_run_id:
            return await _schedule_resume(engine=WorkflowEngine(db), link=link, step_run_id=step_run_id)
    except Exception:
        logger.exception("Research wait delivery failed for wait {}", link["wait_id"])
    finally:
        if owns_db and db is not None:
            await asyncio.to_thread(_close_workflows_db, db)
    return False


def _dispatch(pending: list[dict], *, verify_source: bool) -> None:
    for link in pending:
        task = asyncio.create_task(_deliver(link, verify_source=verify_source))
        _background_deliveries.add(task)
        task.add_done_callback(_background_deliveries.discard)


def _read_pending(*, db=None, notification=None, after_wait_id=None):
    owns_db = db is None
    db = db or _build_workflows_db()
    try:
        if notification is not None:
            db.claim_research_waits_for_resume(**notification)
            return db.list_pending_research_waits(**notification)
        return db.list_pending_research_waits(after_wait_id=after_wait_id, include_waiting=True)
    finally:
        if owns_db:
            _close_workflows_db(db)


async def schedule_research_wait_recovery(after_wait_id: str | None = None) -> str | None:
    """Inspect one page on the recurring owner's rescan, rotating past unresolved checkpoints."""
    pending = await asyncio.to_thread(_read_pending, after_wait_id=after_wait_id)
    _dispatch(pending, verify_source=True)
    return pending[-1]["wait_id"] if len(pending) == 50 else None


async def resume_workflows_waiting_on_research_checkpoint(
    *,
    research_run_id: str,
    checkpoint_id: str,
    owner_user_id: str,
    tenant_id: str = "default",
    db: WorkflowsDatabase | None = None,
) -> int:
    """Commit the owner's notification before dispatching. Recovery can redeliver an unstarted step."""
    if not research_run_id or not checkpoint_id or not owner_user_id or not tenant_id:
        return 0
    scope = {
        "research_run_id": research_run_id,
        "checkpoint_id": checkpoint_id,
        "owner_user_id": owner_user_id,
        "tenant_id": tenant_id,
    }
    try:
        pending = await asyncio.to_thread(_read_pending, db=db, notification=scope)
        if db is None:
            _dispatch(pending, verify_source=False)
            return len(pending)
        delivered = 0
        for link in pending:
            delivered += await _deliver(link, verify_source=False, db=db)
        return delivered
    except Exception:
        logger.exception("Failed to deliver research checkpoint {}", checkpoint_id)
        return 0
