"""Scheduler handler for ACP agent runs.

Registered as ``acp_run`` -- creates an ACP session, sends a prompt,
and returns the result.  Intended for scheduled/async agent execution.

Location: tldw_Server_API/app/core/Scheduler/handlers/acp.py
"""
from __future__ import annotations

import contextlib
import time
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPResponseError, ACPTransportError
from tldw_Server_API.app.core.Agent_Client_Protocol.run_controls import RunControlError, sandbox_required
from tldw_Server_API.app.core.Agent_Client_Protocol.session_creation import create_runner_session
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.Scheduler.base.exceptions import PermanentTaskError
from tldw_Server_API.app.core.Scheduler.base.registry import task


@task(name="acp_run", max_retries=1, timeout=7200, queue="acp")
async def _scheduled_acp_run(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise PermanentTaskError("Invalid ACP task payload")
    return await _run(payload, scheduled=True)


async def acp_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute an ACP agent prompt as a scheduled task.

    Expected payload keys
    ---------------------
    user_id : int
        Owner of the run.
    prompt : str | list[dict]
        The prompt to send to the agent.
    cwd : str, optional
        Working directory for the agent (default ``/workspace``).
    agent_type : str, optional
        Agent type identifier.
    persona_id : str, optional
        Persona context for session creation.
    workspace_id : str, optional
        Workspace context for session creation.
    workspace_group_id : str, optional
        Workspace group context for session creation.
    scope_snapshot_id : str, optional
        Scope snapshot for session creation.

    Returns
    -------
    dict
        ``{"session_id": str|None, "result": Any, "usage": dict,
        "duration_ms": int, "error": str|None}``
    """
    return await _run(payload, scheduled=False)


async def _run(payload: dict[str, Any], *, scheduled: bool) -> dict[str, Any]:
    start = time.monotonic()
    user_id = payload.get("user_id")
    prompt = payload.get("prompt", "")

    if not user_id:
        if scheduled:
            raise PermanentTaskError("Missing user_id")
        return {
            "session_id": None,
            "result": None,
            "usage": {},
            "duration_ms": 0,
            "error": "Missing user_id",
        }

    if await blocked_owners.owner_blocked_async(user_id):
        return {"status": "skipped", "reason": blocked_owners.OWNER_BLOCKED_REASON}

    # Normalize prompt to message-list format
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]

    session_id: str | None = None
    try:
        # Lazy import to avoid circular imports at module load time.
        # Mirrors the import pattern used by the ACP stage adapter.
        from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import (
            get_runner_client,
        )

        owner_id = int(user_id)
        if not isinstance(prompt, list) or any(not isinstance(part, dict) for part in prompt):
            raise ValueError("Invalid ACP prompt")
        sandbox = sandbox_required(payload)
        runner = await get_runner_client()
        if sandbox:
            from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import ACPSandboxRunnerManager

            if not isinstance(runner, ACPSandboxRunnerManager):
                raise RunControlError("sandbox_unavailable")
        session_id = await create_runner_session(
            runner, cwd=payload.get("cwd", "/workspace"), user_id=owner_id, agent_type=payload.get("agent_type"),
            persona_id=payload.get("persona_id"), workspace_id=payload.get("workspace_id"),
            workspace_group_id=payload.get("workspace_group_id"), scope_snapshot_id=payload.get("scope_snapshot_id"),
        )

        # Send the prompt
        result = await runner.prompt(session_id, prompt)

        usage = result.get("usage", {}) if isinstance(result, dict) else {}
        duration_ms = int((time.monotonic() - start) * 1000)

        return {
            "session_id": session_id,
            "result": result,
            "usage": usage,
            "duration_ms": duration_ms,
            "error": None,
        }

    except Exception as exc:
        if scheduled:
            if isinstance(exc, RunControlError):
                raise PermanentTaskError(str(exc)) from exc
            if isinstance(exc, (ValueError, TypeError, PermissionError, FileNotFoundError)) or (
                isinstance(exc, ACPResponseError)
                and not isinstance(exc, ACPTransportError)
                and not isinstance(exc.__cause__, (ConnectionError, TimeoutError))
            ):
                raise PermanentTaskError("ACP task rejected") from exc
            raise RuntimeError("ACP runner failed") from exc
        logger.error("acp_run failed: {}", exc)
        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "session_id": session_id,
            "result": None,
            "usage": {},
            "duration_ms": duration_ms,
            "error": str(exc),
        }
    finally:
        # Always attempt to close the session so resources are freed.
        if session_id is not None:
            with contextlib.suppress(Exception):
                await runner.close_session(session_id)  # type: ignore[possibly-undefined]
