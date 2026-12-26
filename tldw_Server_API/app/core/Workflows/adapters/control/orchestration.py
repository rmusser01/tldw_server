"""Workflow orchestration adapters: workflow_call.

These adapters handle sub-workflow execution.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from loguru import logger

from tldw_Server_API.app.core.exception_types import MODERATION_EXECUTION_REASONS, ModerationExecutionError
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.control._config import WorkflowCallConfig

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowRun
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine


@registry.register(
    "workflow_call",
    category="control",
    description="Call another workflow as a sub-workflow",
    parallelizable=False,
    tags=["control", "orchestration"],
    config_model=WorkflowCallConfig,
)
async def run_workflow_call_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Call another workflow as a sub-workflow.

    Config:
      - workflow_id: str
      - inputs: dict (inputs for sub-workflow)
      - wait: bool (default True) - wait for completion
      - timeout_seconds: int (default 300)
    Output: { "run_id": str, "status": str, "outputs": dict }
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    workflow_id = config.get("workflow_id")
    if not workflow_id:
        return {"error": "missing_workflow_id", "result": None}

    try:
        from tldw_Server_API.app.core.Workflows.engine import EngineConfig, WorkflowEngine

        # A prior step may be named user_id or tenant_id. Take both from the
        # stored parent, never from rendered inputs or previous step outputs.
        db = context["workflow_db"]
        parent = db.get_run(context["run_id"])
        if not parent or not parent.user_id or not parent.tenant_id:
            return {"error": "workflow_call_error", "result": None}
        if parent.status == "cancelled" or parent.cancel_requested:
            return {"__status__": "cancelled"}

        workflow = db.get_definition(int(workflow_id)) if str(workflow_id).isdecimal() else None
        if (
            not workflow
            or not workflow.is_active
            or workflow.tenant_id != parent.tenant_id
            or str(workflow.owner_id) != str(parent.user_id)
        ):
            return {"error": f"workflow_not_found: {workflow_id}", "result": None}

        ancestry = json.loads(parent.metadata_json or "{}").get("workflow_ancestors", [])
        if parent.workflow_id is not None:
            ancestry = [*ancestry, parent.workflow_id]
        if workflow.id in ancestry:
            return {"error": "workflow_call_cycle", "result": None}

        # The engine keeps the step run ID across automatic retries. A timed
        # out call must never dispatch a second child for the same step run.
        step_id = context.get("step_run_id")
        run_id = str(uuid5(NAMESPACE_URL, f"workflow:{parent.run_id}:{step_id}") if step_id else uuid4())
        wait = config.get("wait", True)
        existing = db.get_run(run_id)
        if existing is not None:
            if (
                existing.workflow_id != workflow.id
                or existing.tenant_id != parent.tenant_id
                or existing.user_id != parent.user_id
            ):
                return {"error": "workflow_call_error", "result": None}
            return _child_result(existing, wait=wait)

        timeout = int(config.get("timeout_seconds", 300))
        engine = WorkflowEngine(db=db, config=EngineConfig(tenant_id=parent.tenant_id))
        db.create_run(
            run_id=run_id,
            workflow_id=workflow.id,
            tenant_id=parent.tenant_id,
            user_id=parent.user_id,
            inputs=config.get("inputs") or {},
            definition_version=workflow.version,
            definition_snapshot=json.loads(workflow.definition_json),
            metadata={"parent_run_id": parent.run_id, "workflow_ancestors": ancestry},
        )
        return await _dispatch_child(
            engine, run_id, wait=wait, timeout=timeout, is_cancelled=context.get("is_cancelled")
        )
    except ModerationExecutionError:
        raise
    except Exception as exc:
        logger.warning("Workflow call failed ({})", type(exc).__name__)
        return {"error": "workflow_call_error", "result": None}


async def _dispatch_child(
    engine: WorkflowEngine,
    run_id: str,
    *,
    wait: bool,
    timeout: int,
    is_cancelled: Callable[[], bool] | None,
) -> dict[str, Any]:
    """Submit once or supervise an inline child through cancellation and teardown."""
    from tldw_Server_API.app.core.Workflows.engine import RunMode

    task = None
    try:
        if not wait:
            engine.submit(run_id, mode=RunMode.ASYNC)
            return {"run_id": run_id, "status": "submitted", "async": True}

        # The parent already holds scheduler capacity. Queuing a child behind
        # it would deadlock a tenant with a single slot.
        task = asyncio.create_task(engine.start_run(run_id, mode=RunMode.SYNC))
        async with asyncio.timeout(timeout):
            while not task.done():
                if callable(is_cancelled) and is_cancelled():
                    engine.cancel(run_id, reason="parent_cancelled")
                    return {"__status__": "cancelled"}
                await asyncio.wait({task}, timeout=0.1)
            await task
    except TimeoutError:
        engine.cancel(run_id, reason="workflow_timeout")
        return {"error": "workflow_timeout", "run_id": run_id}
    except asyncio.CancelledError:
        engine.cancel(run_id, reason="parent_cancelled")
        raise
    except Exception:
        engine.cancel(run_id, reason="workflow_call_error")
        raise
    finally:
        # Record cancellation before the task releases its subprocess handles.
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    return _child_result(engine.db.get_run(run_id), wait=True)


def _child_result(run: WorkflowRun, *, wait: bool) -> dict[str, Any]:
    """Render the durable outcome without exposing raw child failure details."""
    if run.status == "cancelled":
        return {
            "error": (
                run.status_reason
                if run.status_reason in {"workflow_timeout", "workflow_call_error"}
                else "workflow_cancelled"
            ),
            "run_id": run.run_id,
        }
    if not wait:
        return {"run_id": run.run_id, "status": "submitted", "async": True}
    if run.status == "failed":
        if run.status_reason == "moderation_unavailable":
            reason = run.error if run.error in MODERATION_EXECUTION_REASONS else "invalid_response"
            raise ModerationExecutionError(reason) from None
        return {"error": "workflow_failed", "run_id": run.run_id, "status": run.status, "outputs": {}, "result": None}
    outputs = json.loads(run.outputs_json) if run.outputs_json else None
    return {"run_id": run.run_id, "status": run.status, "outputs": outputs or {}, "result": outputs}
