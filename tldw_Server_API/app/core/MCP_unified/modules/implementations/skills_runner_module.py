"""One verified Skill snapshot, one managed completion, no nested execution."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from pathlib import Path
from threading import Event
from typing import Any

from tldw_Server_API.app.core.MCP_unified.execution_outcomes import ExpectedToolFailure
from tldw_Server_API.app.core.MCP_unified.execution_outcomes import ExpectedToolFailureReason as Reason
from tldw_Server_API.app.core.MCP_unified.interfaces.model_completion import (
    ManagedModelCompletionPort,
    ModelCompletionCapabilities,
    ModelCompletionFailure,
    ModelCompletionResult,
    ModelFailureDomain,
    ModelInvocationIdentity,
    ModelResponseIssue,
)
from tldw_Server_API.app.core.MCP_unified.protocol_types import AuthenticatedExecutionScope, RequestContext
from tldw_Server_API.app.core.Skills import execution_snapshot as snapshots
from tldw_Server_API.app.core.Skills.skill_parser import SKILL_NAME_PATTERN

from ..base import BaseModule, ModuleConfig, create_tool_definition
from .skills_runner_prompt import SkillPromptTooLarge, render_skill_request
from .skills_runner_settings import SkillsRunnerSettings

_TOOL = "skills.run"
_KEYS = frozenset({"skill_name", "arguments"})
_PROHIBITED = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_SNAPSHOT_REASONS = {
    snapshots._SnapshotFailure.NOT_FOUND: Reason.SKILL_NOT_FOUND,
    snapshots._SnapshotFailure.CHANGED: Reason.SKILLS_UNAVAILABLE,
    snapshots._SnapshotFailure.UNAVAILABLE: Reason.SKILLS_UNAVAILABLE,
    snapshots._SnapshotFailure.INTEGRITY_UNAVAILABLE: Reason.SKILLS_UNAVAILABLE_SHARED,
    snapshots._SnapshotFailure.REQUIRES_FORK: Reason.SKILL_RUN_REQUIRES_FORK,
    snapshots._SnapshotFailure.TOOLS_UNSUPPORTED: Reason.SKILL_RUN_TOOLS_UNSUPPORTED,
    snapshots._SnapshotFailure.MODEL_SELECTOR_UNSUPPORTED: Reason.SKILL_RUN_MODEL_SELECTOR_UNSUPPORTED,
}
_REQUEST_REASONS = {
    "model_policy_refused": Reason.LLM_POLICY_REFUSED,
    "model_quota_exceeded": Reason.SKILL_RUN_QUOTA_EXCEEDED,
    "model_egress_denied": Reason.SKILL_RUN_EGRESS_DENIED,
    "model_completion_timeout": Reason.SKILL_RUN_TIMEOUT,
    "invalid_model_output": Reason.SKILL_RUN_INVALID_PROVIDER_RESPONSE,
    "model_response_invalid": Reason.SKILL_RUN_INVALID_PROVIDER_RESPONSE,
}


def _model_reason(error: ModelCompletionFailure) -> Reason:
    """Only the port's explicit shared failure domain can count against the breaker."""
    if error.domain is ModelFailureDomain.SHARED_INFRASTRUCTURE:
        return Reason.SKILL_RUN_PROVIDER_UNAVAILABLE_SHARED
    if error.domain is ModelFailureDomain.CREDENTIAL_SCOPE and error.code in {
        "provider_disabled",
        "model_denied",
        "model_not_allowed",
    }:
        return Reason.LLM_POLICY_REFUSED
    if error.domain is not ModelFailureDomain.REQUEST:
        return Reason.SKILL_RUN_PROVIDER_UNAVAILABLE
    if error.code == "invalid_model_output":
        if error.response_issue is ModelResponseIssue.UNEXPECTED_TOOL_CALL:
            return Reason.SKILL_RUN_UNEXPECTED_TOOL_CALL
        if error.response_issue is ModelResponseIssue.OUTPUT_TOO_LARGE:
            return Reason.SKILL_RUN_OUTPUT_TOO_LARGE
    if error.code == "model_response_invalid" and error.response_issue is ModelResponseIssue.ENVELOPE_TOO_LARGE:
        return Reason.SKILL_RUN_PROVIDER_RESPONSE_TOO_LARGE
    return _REQUEST_REASONS.get(error.code, Reason.SKILL_RUN_PROVIDER_UNAVAILABLE)


def _identity(context: RequestContext | None) -> tuple[ModelInvocationIdentity, Path]:
    """Freeze only authenticated fields before crossing the worker boundary."""
    if not isinstance(context, RequestContext):
        raise PermissionError("skills_user_context_required")
    user: object = context.user_id
    if type(user) is str and re.fullmatch(r"[1-9][0-9]{0,18}", user):
        user = int(user)
    scope = context.server_auth_scope
    if (
        type(user) is not int
        or not 0 < user < 2**63
        or (scope is not None and type(scope) is not AuthenticatedExecutionScope)
    ):
        raise PermissionError("skills_user_context_required")
    try:
        identity = ModelInvocationIdentity(
            user_id=user,
            active_team_id=scope.active_team_id if scope else None,
            active_organization_id=scope.active_org_id if scope else None,
            execution_id=str(uuid.uuid4()),
        )
    except (ValueError, TypeError):
        raise PermissionError("skills_user_context_required") from None
    # The host returns empty paths when the authenticated user's storage is offline.
    path = context.db_paths.get("chacha") if type(context.db_paths) is dict else None
    if path is None:
        raise ExpectedToolFailure(Reason.SKILLS_UNAVAILABLE)
    if not isinstance(path, (str, Path)) or not Path(path).is_absolute():
        raise PermissionError("skills_user_context_required")
    return identity, Path(path)


def validate_runner_config(config: ModuleConfig) -> SkillsRunnerSettings:
    """Validate before port construction and again on direct module initialization."""
    settings: SkillsRunnerSettings = SkillsRunnerSettings.model_validate(config.settings)
    minimum = (
        settings.snapshot_timeout_seconds + settings.run_timeout_seconds + settings.cancellation_cleanup_seconds + 1
    )
    if (
        type(config.max_retries) is not int
        or config.max_retries != 0
        or type(config.max_concurrent) is not int
        or not 1 <= config.max_concurrent <= 32
        or type(config.timeout_seconds) is not int
        or not minimum <= config.timeout_seconds <= 300
        or not callable(config.skill_integrity_resolver)
    ):
        raise ValueError("Invalid Skills runner configuration")
    return settings


def model_port_ready(port: ManagedModelCompletionPort | None) -> bool:
    """Recheck certification and health, including immediately before dispatch."""
    try:
        return (
            port is not None
            and type(port.capabilities) is ModelCompletionCapabilities
            and port.capabilities == ModelCompletionCapabilities(True, True, True, True, True)
            and port.is_healthy() is True
            and callable(port.complete)
            and callable(port.shutdown)
            and callable(port.wait_for_shutdown_completion)
        )
    except Exception:  # noqa: BLE001 - do not surface private dependency errors
        return False


class SkillsRunnerModule(BaseModule):
    """Isolated, effectful model-only runner with bounded snapshot workers."""

    _health_cache_seconds = 0
    _neutral_validation_errors = (PermissionError, ValueError)

    async def on_initialize(self) -> None:
        config = self.config
        # The registry calls shutdown even if readiness changes during initialization.
        self._workers: dict[asyncio.Task[snapshots.SkillRunSnapshot], Event] = {}
        self._closing = False
        self._port = config.model_completion_port
        self._settings = validate_runner_config(config)
        self._reserve = self._settings.run_timeout_seconds + self._settings.cancellation_cleanup_seconds + 1
        if self._port is None or not model_port_ready(self._port):
            raise ValueError("Invalid Skills runner configuration")
        self._admission_reserve = (self._reserve, Reason.SKILLS_UNAVAILABLE)
        self._capacity = config.max_concurrent

    async def check_health(self) -> dict[str, bool]:
        return {"model": not self._closing and model_port_ready(self._port)}

    async def on_shutdown(self) -> None:
        """The registry owns this await through deferred server shutdown."""
        self._closing = True
        if self._port is None:
            return
        for stop in self._workers.values():
            stop.set()
        try:
            await self._port.shutdown()
        finally:
            try:
                await self._port.wait_for_shutdown_completion()
            finally:
                if self._workers:
                    await asyncio.wait(tuple(self._workers))

    async def get_tools(self) -> list[dict[str, Any]]:
        tool = create_tool_definition(
            name=_TOOL,
            description=(
                "Execute one fork-mode Skill through one configured model completion. "
                "Skill content and arguments may be sent to the configured provider. "
                "No tools or supporting files are available."
            ),
            parameters={
                "properties": {
                    "skill_name": {"type": "string", "pattern": SKILL_NAME_PATTERN.pattern, "maxLength": 64},
                    "arguments": {"type": "string", "default": "", "maxLength": 10000},
                },
                "required": ["skill_name"],
            },
            metadata={
                "category": "model_execution",
                "eval_envelope_only": True,
                "write_capable": True,
                "uses_network": True,
                "rate_limit_fail_closed": True,
            },
        )
        tool["inputSchema"]["additionalProperties"] = False
        tool["annotations"] = {"readOnlyHint": False}
        return [tool]

    def is_write_tool_call(
        self, tool_name: str, arguments: dict[str, Any], tool_def: dict[str, Any] | None = None
    ) -> bool:
        return tool_name == _TOOL

    def sanitize_input(self, input_data: Any, _depth: int = 0) -> Any:
        """Reject invalid values instead of mutating instruction text."""
        self.validate_tool_arguments(_TOOL, input_data)
        return dict(input_data)

    def validate_tool_arguments(self, tool_name: str, arguments: dict[str, Any]) -> None:
        if tool_name != _TOOL or type(arguments) is not dict or not arguments.keys() <= _KEYS:
            raise ValueError("Invalid Skills runner parameters")
        name = arguments.get("skill_name")
        raw = arguments.get("arguments", "")
        if type(name) is not str or not SKILL_NAME_PATTERN.fullmatch(name):
            raise ValueError("Invalid skill_name")
        if type(raw) is not str or len(raw) > 10000 or _PROHIBITED.search(raw) or len(raw.encode()) > 40000:
            raise ValueError("Invalid Skill arguments")

    def _worker_finished(self, task: asyncio.Task[snapshots.SkillRunSnapshot]) -> None:
        self._workers.pop(task, None)
        if not task.cancelled():
            task.exception()  # Retrieve late exceptions even when the caller is gone.

    async def _snapshot(self, user_id: int, path: Path, name: str, cutoff: float) -> snapshots.SkillRunSnapshot:
        loop = asyncio.get_running_loop()
        end = min(cutoff, loop.time() + self._settings.snapshot_timeout_seconds)
        if self._closing or len(self._workers) >= self._capacity or end <= loop.time():
            raise ExpectedToolFailure(Reason.SKILLS_UNAVAILABLE)
        stop = Event()
        deadline = time.monotonic() + (end - loop.time())

        def capture() -> snapshots.SkillRunSnapshot:
            if stop.is_set() or time.monotonic() >= deadline:
                raise snapshots._SnapshotError(snapshots._SnapshotFailure.UNAVAILABLE)
            resolve = self.config.skill_integrity_resolver
            return snapshots.load_skill_run_snapshot(
                user_id=user_id,
                db_path=path,
                name=name,
                resolver=resolve() if resolve else None,
                deadline=deadline,
                stop=stop,
            )

        worker = asyncio.create_task(asyncio.to_thread(capture), name="mcp-skill-snapshot")
        self._workers[worker] = stop
        worker.add_done_callback(self._worker_finished)
        # asyncio.wait leaves the worker running on caller cancellation or timeout.
        try:
            done, _ = await asyncio.wait({worker}, timeout=max(0.0, end - loop.time()))
            if not done or self._closing or loop.time() >= end:
                raise ExpectedToolFailure(Reason.SKILLS_UNAVAILABLE)
            try:
                return worker.result()
            except snapshots._SnapshotError as exc:
                raise ExpectedToolFailure(_SNAPSHOT_REASONS[exc.reason]) from None
            except Exception:  # noqa: BLE001 - unclassified shared loader failure
                raise ExpectedToolFailure(Reason.SKILLS_UNAVAILABLE_SHARED) from None
        finally:
            stop.set()

    async def execute_tool(
        self, tool_name: str, arguments: dict[str, Any], context: RequestContext | None = None
    ) -> dict[str, Any]:
        self.validate_tool_arguments(tool_name, arguments)
        identity, path = _identity(context)
        deadline = self.execution_deadline()
        if not self._initialized or self._closing or deadline is None:
            raise ExpectedToolFailure(Reason.SKILLS_UNAVAILABLE)
        if not model_port_ready(self._port):
            raise ExpectedToolFailure(Reason.SKILL_RUN_PROVIDER_UNAVAILABLE_SHARED)
        cutoff = deadline - self._reserve
        name, raw = arguments["skill_name"], arguments.get("arguments", "")
        snapshot = await self._snapshot(identity.user_id, path, name, cutoff)
        try:
            request = render_skill_request(snapshot, raw, self._settings)
        except SkillPromptTooLarge:
            raise ExpectedToolFailure(Reason.SKILL_RUN_PROMPT_TOO_LARGE) from None
        # Deliver cancellation queued during synchronous rendering before a billable call.
        await asyncio.sleep(0)
        port = self._port
        if port is None or not model_port_ready(port):
            raise ExpectedToolFailure(Reason.SKILL_RUN_PROVIDER_UNAVAILABLE_SHARED)
        if self._closing or asyncio.get_running_loop().time() >= cutoff:
            raise ExpectedToolFailure(Reason.SKILLS_UNAVAILABLE)
        try:
            result = await port.complete(request, identity)
        except ModelCompletionFailure as exc:
            raise ExpectedToolFailure(_model_reason(exc)) from None
        except Exception:  # noqa: BLE001 - keep unexpected provider details out of diagnostics
            raise RuntimeError("Model completion failed") from None
        if type(result) is not ModelCompletionResult or type(result.content) is not str:
            raise ExpectedToolFailure(Reason.SKILL_RUN_INVALID_PROVIDER_RESPONSE)
        # Policy postprocessing may replace text after the transport's normalization.
        output = result.content
        if len(output) > request.max_output_chars:
            raise ExpectedToolFailure(Reason.SKILL_RUN_OUTPUT_TOO_LARGE)
        if not output.strip() or _PROHIBITED.search(output) or "\r" in output:
            raise ExpectedToolFailure(Reason.SKILL_RUN_INVALID_PROVIDER_RESPONSE)
        if len(output.encode()) > request.max_output_bytes:
            raise ExpectedToolFailure(Reason.SKILL_RUN_OUTPUT_TOO_LARGE)
        return {
            "status": "completed",
            "skill_name": snapshot.name,
            "skill_version": snapshot.version,
            "execution_mode": "fork",
            "output": output,
            "tools_used": 0,
            "supporting_files_used": False,
            "dry_run": False,
        }
