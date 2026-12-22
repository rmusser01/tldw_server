"""
Scheduler task handlers for Workflows integration.

Registers a `workflow_run` task that can be scheduled or enqueued to
start a workflow run from the internal Workflows engine.

Location: tldw_Server_API/app/core/Scheduler/handlers/workflows.py
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import resolve_user_id_value
from tldw_Server_API.app.core.DB_Management.DB_Manager import (
    create_workflows_database,
    get_content_backend_instance,
)
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Scheduler.base.registry import task
from tldw_Server_API.app.core.Scheduler.recurring_skip import current_skip_run_id
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine
from tldw_Server_API.app.core.Watchlists.briefing_delivery import (
    BriefingArtifactsNotReadyError,
    record_audio_workflow_skipped,
    record_audio_workflow_terminal,
)


def _get_wf_db() -> WorkflowsDatabase:
    backend = get_content_backend_instance()
    return create_workflows_database(backend=backend)


def _resolve_payload_user_id(payload: dict[str, Any]) -> str:
    return resolve_user_id_value(
        payload.get("user_id"),
        missing_detail="workflow_run: user_id is required in multi-user mode",
    )


@task(name="workflow_run", max_retries=0, timeout=3600, queue="workflows")
async def workflow_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Scheduler handler that enqueues/executes a Workflows run.

    Expected payload keys:
      - workflow_id: int (optional if definition_snapshot provided)
      - inputs: dict
      - user_id: str (owner of the run; used for RBAC/attribution)
      - tenant_id: str (optional; defaults to 'default')
      - mode: 'async'|'sync' (default 'async')
      - validation_mode: 'block'|'non-block' (default 'block')
      - definition_snapshot: dict (optional; ad-hoc run definition)
      - metadata: dict (optional; persisted on the run and exposed to adapters)
      - virtual_key_schedule_id: live recurring schedule to verify at engine admission
      - secrets: dict[str,str] (optional; injected ephemerally into engine context)

    Returns:
      { "run_id": str, "status": "queued"|terminal, "succeeded": bool | None }
    """
    db = _get_wf_db()

    # Validate payload minimal shape
    inputs = payload.get("inputs") or {}
    if not isinstance(inputs, dict):
        raise ValueError("workflow_run: inputs must be a dict")

    user_id = _resolve_payload_user_id(payload)
    tenant_id = str(payload.get("tenant_id") or "default")
    workflow_id = payload.get("workflow_id")
    definition_snapshot = payload.get("definition_snapshot")
    resume_run_id = str(payload.get("resume_run_id") or "").strip() or None
    resume_step_id = str(payload.get("resume_step_id") or "").strip() or None
    definition_version = None
    if resume_run_id is None and workflow_id is not None:
        saved_definition = db.get_definition(int(workflow_id))
        if (
            saved_definition is None
            or saved_definition.tenant_id != tenant_id
            or str(saved_definition.owner_id) != str(user_id)
        ):
            raise ValueError("workflow_run: saved workflow not found")
        definition_snapshot = json.loads(saved_definition.definition_json or "{}")
        if not isinstance(definition_snapshot, dict):
            raise ValueError("workflow_run: saved definition must be a dict")
        definition_version = saved_definition.version
    if resume_run_id is None and workflow_id is None and not definition_snapshot:
        raise ValueError("workflow_run: must provide workflow_id or definition_snapshot")
    if bool(resume_run_id) != bool(resume_step_id):
        raise ValueError("workflow_run: resume_run_id and resume_step_id are required together")
    raw_metadata = payload.get("metadata")
    if raw_metadata is not None and not isinstance(raw_metadata, dict):
        raise ValueError("workflow_run: metadata must be a dict when provided")
    metadata = raw_metadata or {}
    schedule_id = payload.get("virtual_key_schedule_id")
    if schedule_id is not None and (
        not isinstance(schedule_id, str) or not schedule_id.strip()
        or workflow_id is None or resume_run_id or metadata
        or "secrets" in payload or "definition_snapshot" in payload
        or str(payload.get("user_id")) != user_id
    ):
        raise ValueError("workflow_run: invalid recurring credential request")
    if await blocked_owners.owner_blocked_async(user_id):
        if metadata.get("source") == "watchlist_audio_briefing":
            try:
                record_audio_workflow_skipped(
                    user_id=int(user_id), metadata=metadata, reason=blocked_owners.OWNER_BLOCKED_REASON
                )
            except (BriefingArtifactsNotReadyError, KeyError) as exc:
                # Still skip normally so the dependent delivery task runs and closes its own records.
                logger.warning(
                    f"workflow_run: could not close the audio attempt of blocked user {user_id}: {type(exc).__name__}"
                )
        return {"status": "skipped", "reason": blocked_owners.OWNER_BLOCKED_REASON}
    if isinstance(definition_snapshot, dict):
        definition_snapshot = dict(definition_snapshot)
        existing_definition_metadata = definition_snapshot.get("metadata")
        merged_definition_metadata = {
            **(existing_definition_metadata if isinstance(existing_definition_metadata, dict) else {}),
            **metadata,
        }
        if merged_definition_metadata:
            definition_snapshot["metadata"] = merged_definition_metadata

    run_mode = str(payload.get("mode") or "async").lower()
    if metadata.get("source") == "watchlist_audio_briefing":
        run_mode = "sync"
    mode = RunMode.SYNC if run_mode == "sync" else RunMode.ASYNC
    validation_mode = str(payload.get("validation_mode") or "block")

    # Create run
    scheduled_id = current_skip_run_id()
    run_id = resume_run_id or scheduled_id or __import__("uuid").uuid4().hex
    previous = await asyncio.to_thread(db.get_run, scheduled_id) if scheduled_id and not resume_run_id else None
    if previous is not None:
        if str(previous.user_id) != user_id or previous.tenant_id != tenant_id:
            raise ValueError("workflow_run: scheduled run not found")
        # A reclaimed lease can find a row created just before an interrupted
        # engine handoff. Reuse that queued ID and its quota admission.
        if previous.status != "queued":
            return {"run_id": scheduled_id, "status": previous.status}
    if resume_run_id:
        existing_run = db.get_run(resume_run_id)
        if (
            existing_run is None
            or str(existing_run.user_id) != str(user_id)
            or str(existing_run.tenant_id) != tenant_id
        ):
            raise ValueError("workflow_run: resume run not found")
        db.update_run_metadata(resume_run_id, metadata)
    elif previous is None:
        from tldw_Server_API.app.core.Usage.quota_checks import workflows_runs_consume

        # The check and the daily-ledger write are one atomic operation keyed by
        # this run's id, so two concurrent scheduled runs cannot both pass
        # against the same remaining slot.
        if not (await workflows_runs_consume(user_id, run_id)).allowed:
            raise RuntimeError("Daily workflow run quota exceeded")
        try:
            db.create_run(
                run_id=run_id,
                tenant_id=tenant_id,
                user_id=user_id,
                inputs=inputs,
                workflow_id=int(workflow_id) if workflow_id is not None else None,
                definition_version=definition_version,
                definition_snapshot=definition_snapshot,
                idempotency_key=None,
                session_id=None,
                validation_mode=validation_mode,
                metadata=metadata,
            )
        except Exception as e:
            logger.error(f"workflow_run: failed to create run: {e}")
            raise

    # Inject secrets ephemerally
    secrets = payload.get("secrets")
    try:
        if isinstance(secrets, dict):
            WorkflowEngine.set_run_secrets(run_id, secrets)  # ephemeral; cleared on terminal state
    except Exception as secrets_error:
        logger.debug("Workflow scheduler failed to cache run secrets", exc_info=secrets_error)

    # Submit to engine (respect internal concurrency scheduler)
    engine = WorkflowEngine(db=db)
    if schedule_id is not None:
        engine.bind_schedule(run_id, schedule_id)
    if resume_run_id:
        await engine.continue_run(
            run_id,
            after_step_id="",
            next_step_id=str(resume_step_id),
            retry_resume=True,
        )
    else:
        try:
            engine.submit(run_id, mode=mode)
        except Exception:
            if scheduled_id:
                await asyncio.to_thread(db.fail_unsubmitted_run, run_id)
            raise

    # Optionally wait for terminal state when mode=sync
    if mode == RunMode.SYNC:
        # Poll for completion with backoff (bounded by task timeout)
        deadline = __import__("time").time() + 55 * 60  # 55m safety within 60m timeout
        status: str | None = None
        while __import__("time").time() < deadline:
            r = db.get_run(run_id)
            status = r.status if r else None
            if status in {"succeeded", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.5)
        terminal_status = status or "unknown"
        watchlist_audio = metadata.get("source") == "watchlist_audio_briefing"
        if watchlist_audio:
            record_audio_workflow_terminal(
                user_id=int(user_id),
                tenant_id=tenant_id,
                workflow_run_id=run_id,
                status=terminal_status,
                metadata=metadata,
                workflow_db=db,
                workflow_run=db.get_run(run_id),
            )
        if watchlist_audio and terminal_status != "succeeded":
            raise RuntimeError(f"workflow_run_failed:{terminal_status}")
        return {
            "run_id": run_id,
            "status": terminal_status,
            "succeeded": terminal_status == "succeeded",
        }

    return {"run_id": run_id, "status": "queued"}
