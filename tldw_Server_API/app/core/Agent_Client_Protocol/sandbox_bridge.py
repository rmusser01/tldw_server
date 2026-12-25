"""Async adapter for the synchronous SandboxService session and run lifecycle."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType, SessionSpec, TrustLevel

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Sandbox.service import SandboxService


@dataclass
class SandboxProvisionRequest:
    """Request to provision a sandbox for an agent."""

    user_id: int
    agent_command: list[str]
    agent_env: dict[str, str] = field(default_factory=dict)
    runtime: str | None = None
    trust_level: str = "standard"
    ttl_sec: int = 86400
    network_policy: str = "deny_all"
    workspace_files: list[str] | None = None


@dataclass
class SandboxHandle:
    """Sandbox IDs and optional transport details, when available."""

    sandbox_session_id: str
    run_id: str
    process_stdin: Any | None = None
    process_stdout: Any | None = None
    endpoint: str | None = None
    ssh_endpoint: str | None = None


async def _drain_task(
    task: asyncio.Task[Any],
    *,
    on_cancel: Callable[[], None] | None = None,
) -> asyncio.CancelledError | None:
    """Wait for a task to finish even if repeated cancellations arrive."""
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            cancellation = exc
            if on_cancel is not None:
                on_cancel()
    return cancellation


class SandboxBridge:
    """Adapt SandboxService without blocking the ACP event loop."""

    def __init__(self, sandbox_service: SandboxService) -> None:
        self._service = sandbox_service

    async def provision(self, request: SandboxProvisionRequest) -> SandboxHandle:
        """Transfer the session to the caller only after the run has been admitted."""
        cancelled = threading.Event()
        operation = asyncio.create_task(asyncio.to_thread(self._provision, request, cancelled))
        # Cancellation cannot stop a service thread. Drain it before giving up
        # ownership, including when another cancellation arrives during cleanup.
        cancellation = await _drain_task(operation, on_cancel=cancelled.set)
        if cancellation is not None:
            if not operation.cancelled() and operation.exception() is None:
                cleanup = asyncio.create_task(
                    asyncio.to_thread(self._discard, operation.result().sandbox_session_id)
                )
                cleanup_cancellation = await _drain_task(cleanup)
                if cleanup_cancellation is not None:
                    cancellation = cleanup_cancellation
            raise cancellation
        return operation.result()

    def _provision(self, request: SandboxProvisionRequest, cancelled: threading.Event) -> SandboxHandle:
        """Create a fresh session and let the service resolve its effective run policy."""
        config = load_acp_sandbox_config()
        session_spec = SessionSpec(
            runtime=RuntimeType(request.runtime or config.runtime),
            base_image=config.base_image,
            timeout_sec=request.ttl_sec,
            trust_level=TrustLevel(request.trust_level),
            network_policy=request.network_policy,
        )
        session = self._service.create_session(
            user_id=request.user_id,
            spec=session_spec,
            spec_version="1.0",
            idem_key=None,
            raw_body={},
        )
        try:
            if cancelled.is_set():
                raise asyncio.CancelledError
            run_spec = RunSpec(
                session_id=session.id,
                runtime=None,
                base_image=None,
                command=list(request.agent_command),
                env=dict(request.agent_env),
            )
            run = self._service.start_run_scaffold(
                user_id=request.user_id,
                spec=run_spec,
                spec_version="1.0",
                idem_key=None,
                raw_body={},
                explicit_fields={"session_id", "command", "env"},
            )
            if run.phase in {RunPhase.failed, RunPhase.killed, RunPhase.timed_out}:
                raise RuntimeError(f"Sandbox run {run.id} ended during provisioning ({run.phase.value})")
            if cancelled.is_set():
                raise asyncio.CancelledError
            return SandboxHandle(
                sandbox_session_id=session.id,
                run_id=run.id,
                process_stdin=getattr(run, "stdin", None),
                process_stdout=getattr(run, "stdout", None),
                endpoint=getattr(session, "endpoint", None),
                ssh_endpoint=getattr(session, "ssh_endpoint", None),
            )
        except (Exception, asyncio.CancelledError):
            self._discard(session.id)
            raise

    def _discard(self, session_id: str) -> None:
        """Preserve the original failure if cleanup itself fails."""
        try:
            self._service.destroy_session(session_id)
        except Exception as exc:
            logger.warning("Sandbox cleanup failed for {} ({})", session_id, type(exc).__name__)

    async def teardown(self, handle: SandboxHandle) -> bool:
        """Return the service's deletion result, propagating errors to the caller."""
        return await asyncio.to_thread(self._service.destroy_session, handle.sandbox_session_id)

    async def snapshot(self, handle: SandboxHandle) -> dict[str, Any]:
        """Return the service's snapshot metadata, including snapshot_id."""
        return await asyncio.to_thread(self._service.create_snapshot, handle.sandbox_session_id)

    async def restore(self, handle: SandboxHandle, snapshot_id: str) -> bool:
        """Restore the workspace using the service's normal active-run guard."""
        return await asyncio.to_thread(self._service.restore_snapshot, handle.sandbox_session_id, snapshot_id)
