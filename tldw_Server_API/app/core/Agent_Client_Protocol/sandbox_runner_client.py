from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import socket
import uuid
import weakref
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPSandboxConfig, load_acp_sandbox_config
from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.checkpoint_consumer import CheckpointConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import get_or_create_session_event_bus
from tldw_Server_API.app.core.Agent_Client_Protocol.hardening import (
    bounded_session_update_payload,
    make_session_update_queue,
    prepare_mcp_servers_for_session,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.permission_tiers import determine_permission_tier
from tldw_Server_API.app.core.Agent_Client_Protocol.prompt_utils import normalize_prompt_content
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import (
    PERMISSION_TIMEOUT_SECONDS,
    ACPGovernanceCoordinator,
    ACPGovernanceDeniedError,
    ACPRuntimePolicySupportMixin,
    ActivePrompt,
    PendingPermission,
    SessionWebSocketRegistry,
    _call_session_close_with_fallback,
    _exact_tool_input_hash,
    _is_method_not_found_error,
    _publish_acp_bus_event,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage, ACPResponseError
from tldw_Server_API.app.core.Agent_Client_Protocol.stream_client import ACPStreamClient
from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.config import settings as app_settings
from tldw_Server_API.app.core.Sandbox import default_service as _sandbox_default
from tldw_Server_API.app.core.Sandbox.models import RunSpec, RuntimeType, SessionSpec, TrustLevel
from tldw_Server_API.app.core.Sandbox.policy import SandboxPolicy
from tldw_Server_API.app.core.Sandbox.runners.lima_runner import LimaRunner
from tldw_Server_API.app.core.Sandbox.runtime_capabilities import RuntimePreflightResult, collect_runtime_preflights
from tldw_Server_API.app.core.Sandbox.streams import get_hub
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.services.acp_runtime_policy_service import (
    ACPRuntimePolicyService,
    ACPRuntimePolicySnapshot,
)

_ACP_SANDBOX_NONCRITICAL_EXCEPTIONS = (
    ACPResponseError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _is_self_referential_agent_command(command: str) -> bool:
    """Return True when ACP runner is configured to launch itself as downstream."""
    normalized = (command or "").strip()
    if not normalized:
        return False
    return Path(normalized).name == "tldw-agent-acp"


@dataclass
class SandboxSessionHandle:
    session_id: str
    user_id: int
    sandbox_session_id: str
    run_id: str
    client: ACPStreamClient
    reader_task: asyncio.Task
    ssh_user: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    ssh_private_key: str | None = None
    agent_capabilities: dict[str, Any] | None = None
    persona_id: str | None = None
    workspace_id: str | None = None
    workspace_group_id: str | None = None
    scope_snapshot_id: str | None = None
    checkpoints: CheckpointConsumer | None = None


class ACPSandboxRunnerManager(ACPRuntimePolicySupportMixin):
    def __init__(self, config: ACPSandboxConfig | None = None) -> None:
        self.config = config or load_acp_sandbox_config()
        self._sessions: dict[str, SandboxSessionHandle] = {}
        self._session_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._worker_slots = asyncio.Semaphore(4)
        self._opening: set[asyncio.Future[None]] = set()
        self._stopping = False
        self._updates: dict[str, deque[dict[str, Any]]] = defaultdict(make_session_update_queue)
        self._agent_capabilities: dict[str, Any] = {}
        self._ws_registry: dict[str, SessionWebSocketRegistry] = {}
        self._ws_registry_lock = asyncio.Lock()
        self._active_prompts: dict[str, ActivePrompt] = {}
        self._session_generations: dict[str, int] = {}
        self._ssh_ports_in_use: set[int] = set()
        self._ssh_ports_lock = asyncio.Lock()
        self._governance = ACPGovernanceCoordinator()
        self._runtime_policy_log_label = "ACP sandbox runtime policy"
        self._runtime_policy_service = ACPRuntimePolicyService()
        self._runtime_policy_snapshots: dict[str, ACPRuntimePolicySnapshot] = {}
        self._policy_deadlines: dict[str, float] = {}
        self._runtime_policy_refresh_tasks: dict[str, asyncio.Task[ACPRuntimePolicySnapshot | None]] = {}
        self._runtime_policy_refresh_lock = asyncio.Lock()

    def _control_record_from_handle(
        self,
        sess: SandboxSessionHandle,
        *,
        include_private_key: bool = True,
    ) -> dict[str, Any]:
        return {
            "id": sess.session_id,
            "user_id": int(sess.user_id),
            "sandbox_session_id": sess.sandbox_session_id,
            "run_id": sess.run_id,
            "ssh_host": sess.ssh_host,
            "ssh_port": sess.ssh_port,
            "ssh_user": sess.ssh_user,
            "ssh_private_key": sess.ssh_private_key if include_private_key else None,
            "persona_id": sess.persona_id,
            "workspace_id": sess.workspace_id,
            "workspace_group_id": sess.workspace_group_id,
            "scope_snapshot_id": sess.scope_snapshot_id,
        }

    def _get_sandbox_store(self) -> Any | None:
        try:
            sandbox_service = _sandbox_default.sandbox_service
            orch = getattr(sandbox_service, "_orch", None)
            return getattr(orch, "_store", None)
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return None

    def _store_control_record(self, sess: SandboxSessionHandle, *, required: bool = False) -> bool:
        store = self._get_sandbox_store()
        if store is None:
            if required:
                raise ACPResponseError("ACP sandbox control metadata store is unavailable")
            return False
        putter = getattr(store, "put_acp_session_control", None)
        if not callable(putter):
            if required:
                raise ACPResponseError("ACP sandbox control metadata store does not support ACP session control")
            return False
        control = self._control_record_from_handle(
            sess,
            include_private_key=bool(getattr(self.config, "persist_ssh_private_keys", False)),
        )
        try:
            putter(
                session_id=str(control.get("id") or ""),
                user_id=control.get("user_id"),
                sandbox_session_id=control.get("sandbox_session_id"),
                run_id=control.get("run_id"),
                ssh_host=control.get("ssh_host"),
                ssh_port=control.get("ssh_port"),
                ssh_user=control.get("ssh_user"),
                ssh_private_key=control.get("ssh_private_key"),
                persona_id=control.get("persona_id"),
                workspace_id=control.get("workspace_id"),
                workspace_group_id=control.get("workspace_group_id"),
                scope_snapshot_id=control.get("scope_snapshot_id"),
            )
            return True
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS as exc:
            if required:
                raise ACPResponseError("Failed to persist ACP sandbox session control metadata") from exc
            return False

    def _load_control_record(self, session_id: str) -> dict[str, Any] | None:
        store = self._get_sandbox_store()
        if store is None:
            return None
        getter = getattr(store, "get_acp_session_control", None)
        if not callable(getter):
            return None
        try:
            row = getter(str(session_id))
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return None
        return dict(row) if isinstance(row, dict) else None

    def _delete_control_record(self, session_id: str) -> bool:
        store = self._get_sandbox_store()
        if store is None:
            return False
        deleter = getattr(store, "delete_acp_session_control", None)
        if not callable(deleter):
            return False
        try:
            return bool(deleter(str(session_id)))
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return False

    @property
    def agent_capabilities(self) -> dict[str, Any]:
        return self._agent_capabilities

    @property
    def is_running(self) -> bool:
        return not self._stopping

    @staticmethod
    def _safe_json_summary(payload: Any, *, max_chars: int = 1200) -> str:
        try:
            rendered = json.dumps(payload or {}, sort_keys=True, default=str)
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            rendered = str(payload)
        if len(rendered) > max_chars:
            return rendered[:max_chars]
        return rendered

    @staticmethod
    def _resolve_tool_category(tool_name: str) -> str:
        if isinstance(tool_name, str) and "." in tool_name:
            prefix = tool_name.split(".", 1)[0].strip().lower()
            if prefix:
                return prefix
        return "acp"

    @staticmethod
    def _resolve_governance_rollout_mode(metadata: dict[str, Any] | None = None) -> str:
        """Resolve ACP sandbox rollout mode with optional per-request override."""
        raw_mode = None
        if isinstance(metadata, dict):
            raw_mode = metadata.get("governance_rollout_mode")
        try:
            from tldw_Server_API.app.core import config as app_config

            return app_config.resolve_governance_rollout_mode(
                str(raw_mode) if raw_mode is not None else None
            )
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("ACP sandbox rollout mode resolution failed; defaulting to off: {}", exc)
            candidate = str(raw_mode or "").strip().lower()
            return candidate if candidate in {"off", "shadow", "enforce"} else "off"

    @staticmethod
    def _record_governance_check(
        *,
        surface: str,
        category: str,
        status: str,
        rollout_mode: str,
    ) -> None:
        """Emit ACP sandbox governance metrics using shared MCP collector."""
        try:
            from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import get_metrics_collector

            get_metrics_collector().record_governance_check(
                surface=surface,
                category=category,
                status=status,
                rollout_mode=rollout_mode,
            )
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("ACP sandbox governance metric emit failed open: {}", exc)

    async def _build_governance_metadata(
        self,
        session_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if isinstance(metadata, dict):
            merged.update(metadata)
        merged.setdefault("session_id", str(session_id))
        control = await self._get_session_control_record(session_id)
        if isinstance(control, dict):
            owner = control.get("user_id")
            if owner is not None:
                try:
                    merged.setdefault("user_id", int(owner))
                except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
                    pass
        if user_id is not None:
            merged.setdefault("user_id", int(user_id))
        return merged

    async def check_prompt_governance(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
        *,
        user_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        merged_metadata = await self._build_governance_metadata(
            session_id,
            metadata=metadata,
            user_id=user_id,
        )
        rollout_mode = self._resolve_governance_rollout_mode(merged_metadata)
        if rollout_mode == "off":
            self._record_governance_check(
                surface="acp_prompt",
                category="acp",
                status="unknown",
                rollout_mode=rollout_mode,
            )
            return {
                "action": "allow",
                "status": "allow",
                "category": "acp",
                "rollout_mode": rollout_mode,
            }

        decision = await self._governance.validate_change(
            surface="acp_prompt",
            summary=f"session={session_id}; prompt={self._safe_json_summary(prompt)}",
            category="acp",
            metadata=merged_metadata,
        )
        payload = dict(decision or {})
        payload.setdefault("rollout_mode", rollout_mode)
        status = str(payload.get("action") or payload.get("status") or "unknown").strip().lower() or "unknown"
        self._record_governance_check(
            surface="acp_prompt",
            category="acp",
            status=status,
            rollout_mode=rollout_mode,
        )
        return payload

    async def check_permission_governance(
        self,
        session_id: str,
        tool_name: str,
        tool_arguments: dict[str, Any],
        *,
        tier: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        merged_metadata = await self._build_governance_metadata(
            session_id,
            metadata=metadata,
        )
        merged_metadata.setdefault("permission_tier", tier)
        merged_metadata.setdefault("tool_name", tool_name)
        category = self._resolve_tool_category(tool_name)
        rollout_mode = self._resolve_governance_rollout_mode(merged_metadata)
        if rollout_mode == "off":
            self._record_governance_check(
                surface="acp_permission",
                category=category,
                status="unknown",
                rollout_mode=rollout_mode,
            )
            return {
                "action": "allow",
                "status": "allow",
                "category": category,
                "rollout_mode": rollout_mode,
            }

        decision = await self._governance.validate_change(
            surface="acp_permission",
            summary=(
                f"session={session_id}; tier={tier}; tool={tool_name}; "
                f"input={self._safe_json_summary(tool_arguments)}"
            ),
            category=category,
            metadata=merged_metadata,
        )
        payload = dict(decision or {})
        payload.setdefault("rollout_mode", rollout_mode)
        status = str(payload.get("action") or payload.get("status") or "unknown").strip().lower() or "unknown"
        self._record_governance_check(
            surface="acp_permission",
            category=category,
            status=status,
            rollout_mode=rollout_mode,
        )
        return payload

    async def start(self) -> None:
        self._stopping = False

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        """Serialize publication, restoration and teardown of one session only."""
        return self._session_locks.setdefault(session_id, asyncio.Lock())

    async def _blocking(
        self,
        operation: Callable[..., Any],
        /,
        *args: Any,
        acquired: Callable[[Any], object] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Keep admission cancellable, then own the worker until its outcome is accounted for."""

        async def invoke() -> Any:
            value = await asyncio.to_thread(operation, *args, **kwargs)
            if acquired is not None:
                # Register rollback on the loop even when a caller cancelled during creation.
                acquired(value)
            return value

        async with self._worker_slots:
            if acquired is not None:
                self._ensure_running()
            return await await_cancellation_safe_cleanup(invoke())

    async def _release_backend(self, operation: Callable[..., Any], identifier: str) -> None:
        """Keep independent cleanup steps running when a backend operation fails."""
        try:
            await self._blocking(operation, identifier)
        except Exception as exc:  # noqa: BLE001 - backend failures must not strand remaining resources
            logger.warning("ACP sandbox cleanup failed ({})", type(exc).__name__)

    def _ensure_running(self) -> None:
        if self._stopping:
            raise ACPResponseError("ACP sandbox runner is shutting down")

    @contextlib.asynccontextmanager
    async def _provisioning(self) -> AsyncIterator[contextlib.AsyncExitStack]:
        """Track opens through shutdown and roll back unpublished resources in reverse order."""
        self._ensure_running()
        done = asyncio.get_running_loop().create_future()
        self._opening.add(done)
        rollback = contextlib.AsyncExitStack()
        try:
            yield rollback
        except BaseException:
            await await_cancellation_safe_cleanup(rollback.aclose())
            raise
        finally:
            self._opening.remove(done)
            done.set_result(None)

    async def shutdown(self) -> None:
        self._stopping = True
        await await_cancellation_safe_cleanup(self._shutdown_sessions())

    async def _shutdown_sessions(self) -> None:
        await asyncio.gather(*self._opening)
        for session_id in tuple(self._sessions):
            await self.close_session(session_id)
        for session_id in tuple(self._ws_registry):
            await self._close_session_websockets(session_id)

    async def _open_transport(self, run_id: str) -> tuple[ACPStreamClient, asyncio.Task[None]]:
        """Keep stream subscription, dispatch and reader ownership on this loop."""
        hub = get_hub()

        async def send(data: bytes) -> None:
            hub.push_stdin(run_id, data, required=True)

        client = ACPStreamClient(send_bytes=send)
        try:
            client.set_notification_handler(lambda msg: self._handle_notification(msg, source_client=client))
            client.set_request_handler(lambda msg: self._handle_request(msg, source_client=client))
            queue = hub.subscribe_with_buffer(run_id)
            reader = asyncio.create_task(self._reader_loop(run_id, queue, client))
        except BaseException:
            await await_cancellation_safe_cleanup(client.close())
            raise
        unsubscribe = getattr(hub, "unsubscribe", None)
        if callable(unsubscribe):
            reader.add_done_callback(lambda _: unsubscribe(run_id, queue))
        return client, reader

    @staticmethod
    async def _stop_transport(client: ACPStreamClient, reader: asyncio.Task[None]) -> None:
        """The reader owns client.close once started. Join it before stopping the run."""
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        if reader.cancelled():  # A task cancelled before its first step never executes finally.
            await client.close()

    def _validate_lima_strict_runtime_requirements(
        self,
        *,
        preflight: RuntimePreflightResult | None = None,
    ) -> None:
        runtime = str(self.config.runtime or "").strip().lower()
        if runtime != RuntimeType.lima.value:
            return
        network_policy = str(self.config.network_policy or "deny_all").strip().lower()
        if network_policy not in {"deny_all", "allowlist"}:
            raise ACPResponseError(
                "ACP lima strict policy requires network_policy to be deny_all or allowlist"
            )
        preflight = preflight or LimaRunner().preflight(network_policy=network_policy)
        if preflight.available:
            return
        reasons = list(preflight.reasons or [])
        raise ACPResponseError(
            f"ACP lima strict policy requirements not satisfied: {', '.join(reasons) if reasons else 'unknown'}"
        )

    def _configured_runtime(self) -> RuntimeType:
        runtime_raw = str(self.config.runtime or "").strip().lower()
        try:
            return RuntimeType(runtime_raw)
        except ValueError as exc:
            raise ACPResponseError(f"Unsupported ACP sandbox runtime: {runtime_raw or 'unknown'}") from exc

    def _validate_runtime_requirements(self, runtime: RuntimeType) -> None:
        network_policy = str(self.config.network_policy or "deny_all").strip().lower() or "deny_all"
        if self.config.allowed_egress_hosts:
            raise ACPResponseError(
                "ACP sandbox allowed egress hosts are not enforced by the ACP runner. "
                "Use the core sandbox egress policy or clear ACP_SANDBOX_ALLOWED_EGRESS_HOSTS."
            )
        runtime_preflights = collect_runtime_preflights(network_policy=network_policy)
        preflight = runtime_preflights.get(runtime)
        if runtime == RuntimeType.lima:
            self._validate_lima_strict_runtime_requirements(preflight=preflight)
        if preflight is None:
            return
        if not preflight.available:
            reasons = list(preflight.reasons or [])
            raise ACPResponseError(
                f"ACP {runtime.value} runtime requirements not satisfied: "
                f"{', '.join(reasons) if reasons else 'unknown'}"
            )
        try:
            SandboxPolicy._require_trust_level_supported(
                runtime,
                TrustLevel.standard,
                runtime_preflights={runtime: preflight},
            )
        except SandboxPolicy.PolicyUnsupported as exc:
            reasons = list(getattr(exc, "reasons", []) or [])
            detail = ", ".join(reasons) if reasons else getattr(exc, "requirement", "unsupported")
            raise ACPResponseError(
                f"ACP {runtime.value} runtime requirements not satisfied: {detail}"
            ) from exc

    # -------------------------------------------------------------------------
    # Session lifecycle
    # -------------------------------------------------------------------------

    async def create_session(
        self,
        cwd: str,
        mcp_servers: list[dict[str, Any]] | None = None,
        agent_type: str | None = None,
        user_id: int | None = None,
        persona_id: str | None = None,
        workspace_id: str | None = None,
        workspace_group_id: str | None = None,
        scope_snapshot_id: str | None = None,
        session_env: dict[str, str] | None = None,
    ) -> str:
        if not self.config.enabled:
            raise ACPResponseError("ACP sandbox mode is not enabled")
        if not self.config.agent_command:
            raise ACPResponseError("ACP_SANDBOX_AGENT_COMMAND is required for sandbox mode")
        if _is_self_referential_agent_command(self.config.agent_command):
            raise ACPResponseError(
                "ACP_SANDBOX_AGENT_COMMAND cannot be tldw-agent-acp. "
                "Set it to a downstream ACP-compatible coding agent command "
                "(for example: claude, codex, or opencode)."
            )
        if user_id is None:
            raise ACPResponseError("ACP sandbox sessions require an authenticated user_id")
        if cwd and cwd != "/workspace":
            logger.warning("ACP sandbox ignores host cwd '{}' (using /workspace inside container)", cwd)
        try:
            env_bg = os.getenv("SANDBOX_BACKGROUND_EXECUTION")
            if env_bg is not None:
                background = is_truthy(env_bg)
            else:
                background = bool(getattr(app_settings, "SANDBOX_BACKGROUND_EXECUTION", False))
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            background = False
        if not background:
            raise ACPResponseError("SANDBOX_BACKGROUND_EXECUTION must be enabled for ACP sandbox sessions")
        try:
            env_exec = os.getenv("SANDBOX_ENABLE_EXECUTION")
            if env_exec is not None:
                execute_enabled = is_truthy(env_exec)
            else:
                execute_enabled = bool(getattr(app_settings, "SANDBOX_ENABLE_EXECUTION", False))
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            execute_enabled = False
        if not execute_enabled:
            raise ACPResponseError("SANDBOX_ENABLE_EXECUTION must be enabled for ACP sandbox sessions")
        runtime = self._configured_runtime()
        sandbox_service = _sandbox_default.sandbox_service
        ssh_port: int | None = None
        ssh_key_priv: str | None = None
        ssh_key_pub: str | None = None

        async with self._provisioning() as rollback:
            await self._blocking(self._validate_runtime_requirements, runtime)
            # Create sandbox session
            sess_spec = SessionSpec(
                runtime=runtime,
                base_image=self.config.base_image,
                network_policy=self.config.network_policy or "deny_all",
                trust_level=TrustLevel.standard,
                persona_id=persona_id,
                workspace_id=workspace_id,
                workspace_group_id=workspace_group_id,
                scope_snapshot_id=scope_snapshot_id,
            )
            sandbox_session = await self._blocking(
                sandbox_service.create_session,
                acquired=lambda session: rollback.push_async_callback(
                    self._release_backend,
                    sandbox_service.destroy_session,
                    session.id,
                ),
                user_id=user_id,
                spec=sess_spec,
                spec_version="1.0",
                idem_key=None,
                raw_body={
                    "runtime": self.config.runtime,
                    "base_image": self.config.base_image,
                    "persona_id": persona_id,
                    "workspace_id": workspace_id,
                    "workspace_group_id": workspace_group_id,
                    "scope_snapshot_id": scope_snapshot_id,
                },
            )

            if self.config.ssh_enabled:
                ssh_key_priv, ssh_key_pub = await self._blocking(self._generate_ssh_keypair)
                ssh_port = await self._allocate_ssh_port()
                rollback.push_async_callback(self._release_ssh_port, ssh_port)

            merged_agent_env = {
                **dict(self.config.agent_env or {}),
                **dict(session_env or {}),
            }
            env = {
                "ACP_SSH_USER": self.config.ssh_user,
                "ACP_AGENT_COMMAND": self.config.agent_command,
                "ACP_AGENT_ARGS_JSON": json.dumps(self.config.agent_args),
                "ACP_AGENT_ENV_JSON": json.dumps(merged_agent_env),
                "ACP_WORKSPACE_ROOT": "/workspace",
                "ACP_RUNTIME_HOME": "/workspace/.acp-home",
            }
            if self.config.ssh_enabled and ssh_key_pub:
                env["ACP_SSH_AUTHORIZED_KEY"] = ssh_key_pub
                env["ACP_SSH_PORT"] = str(int(self.config.ssh_container_port))

            port_mappings: list[dict[str, str | int]] = []
            if self.config.ssh_enabled and ssh_port is not None:
                port_mappings = [{
                    "host_ip": self.config.ssh_host,
                    "host_port": ssh_port,
                    "container_port": int(self.config.ssh_container_port),
                }]

            run_spec = RunSpec(
                session_id=sandbox_session.id,
                runtime=runtime,
                base_image=self.config.base_image,
                command=["/usr/local/bin/tldw-acp-entrypoint"],
                env=env,
                interactive=True,
                run_as_root=bool(self.config.run_as_root),
                read_only_root=bool(self.config.read_only_root),
                network_policy=self.config.network_policy or "deny_all",
                trust_level=TrustLevel.standard,
                port_mappings=port_mappings,
                persona_id=persona_id,
                workspace_id=workspace_id,
                workspace_group_id=workspace_group_id,
                scope_snapshot_id=scope_snapshot_id,
            )

            # The interactive process owns the workspace until it exits. This
            # is the last guaranteed idle boundary before the agent can write.
            checkpoints = CheckpointConsumer(sandbox_service, sandbox_session.id)
            initial_snapshot = await checkpoints.capture()
            rollback.push_async_callback(checkpoints.stop, clear=True)
            status = await self._blocking(
                sandbox_service.start_run_scaffold,
                acquired=lambda run: rollback.push_async_callback(
                    self._release_backend, sandbox_service.cancel_run, run.id
                ),
                user_id=user_id,
                spec=run_spec,
                spec_version="1.0",
                idem_key=None,
                raw_body={
                    "runtime": self.config.runtime,
                    "base_image": self.config.base_image,
                    "persona_id": persona_id,
                    "workspace_id": workspace_id,
                    "workspace_group_id": workspace_group_id,
                    "scope_snapshot_id": scope_snapshot_id,
                },
            )
            self._ensure_running()
            client, reader_task = await self._open_transport(status.id)
            rollback.push_async_callback(self._stop_transport, client, reader_task)
            await client.start()
            init_result = await client.call(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": True, "writeTextFile": True},
                        "terminal": True,
                    },
                    "clientInfo": {
                        "name": "tldw-server",
                        "title": "TLDW Server",
                        "version": "0.1.0",
                    },
                },
            )
            capabilities = init_result.result.get("agentCapabilities", {}) if init_result.result else {}

            # Always use container workspace root for ACP sessions
            session_new = await client.call(
                "session/new",
                {
                    "cwd": "/workspace",
                    "mcpServers": prepare_mcp_servers_for_session(mcp_servers),
                    "agentType": agent_type,
                    **({"env": dict(session_env)} if session_env else {}),
                },
            )
            session_id = (session_new.result or {}).get("sessionId")
            if not session_id:
                raise ACPResponseError("Missing sessionId in ACP sandbox response")
            session_id = str(session_id)

            handle = SandboxSessionHandle(
                session_id=session_id,
                user_id=user_id,
                sandbox_session_id=sandbox_session.id,
                run_id=status.id,
                persona_id=persona_id,
                workspace_id=workspace_id,
                workspace_group_id=workspace_group_id,
                scope_snapshot_id=scope_snapshot_id,
                client=client,
                reader_task=reader_task,
                ssh_user=self.config.ssh_user if self.config.ssh_enabled else None,
                ssh_host=self.config.ssh_host if self.config.ssh_enabled else None,
                ssh_port=ssh_port if self.config.ssh_enabled else None,
                ssh_private_key=ssh_key_priv if self.config.ssh_enabled else None,
                agent_capabilities=capabilities,
            )

            async with self._session_lock(session_id):
                if session_id in self._sessions:
                    raise ACPResponseError("Duplicate ACP sandbox session ID")
                try:
                    await self._blocking(self._store_control_record, handle, required=True)
                    self._ensure_running()
                except BaseException:
                    self._updates.pop(session_id, None)
                    await await_cancellation_safe_cleanup(
                        self._release_backend(self._delete_control_record, session_id)
                    )
                    raise
                self._sessions[session_id] = handle
                self._agent_capabilities = capabilities
                try:
                    handle.checkpoints = checkpoints
                    await checkpoints.start(get_or_create_session_event_bus(session_id))
                    if initial_snapshot:
                        sequence = await _publish_acp_bus_event(session_id, "lifecycle", {"action": "workspace_initial"})
                        checkpoints.record(sequence, initial_snapshot)
                except BaseException:
                    self._sessions.pop(session_id, None)
                    self._updates.pop(session_id, None)
                    await await_cancellation_safe_cleanup(
                        self._release_backend(self._delete_control_record, session_id)
                    )
                    raise
            return session_id

    async def prompt(
        self, session_id: str, prompt: list[dict[str, Any]], *,
        on_native_text: Callable[[str], None] | None = None,
        client_ip: str | None = None,
        attempt_id: str | None = None,
        command_id: str | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        if session_id in self._active_prompts:
            raise ACPResponseError("A prompt is already active for this session")
        wire_prompt = normalize_prompt_content(prompt)
        next_local = self._session_generations.get(session_id, 0) + 1
        resolved_gen = max(next_local, int(generation)) if generation is not None and int(generation) > 0 else next_local
        self._session_generations[session_id] = resolved_gen
        operation = ActivePrompt(
            attempt_id=attempt_id or f"att_{uuid.uuid4().hex[:16]}",
            generation=resolved_gen,
            command_id=command_id,
            on_native_text=on_native_text,
            client_ip=client_ip,
        )
        self._active_prompts[session_id] = operation
        try:
            governance = await self.check_prompt_governance(session_id, prompt)
            if self._governance.is_denied_with_enforcement(governance):
                raise ACPGovernanceDeniedError(governance=governance or {})
            sess = await self._get_session(session_id)
            if operation.cancelled:
                raise ACPResponseError("Prompt cancelled before dispatch")
            operation.source_client = sess.client
            operation.task = asyncio.create_task(self._run_prompt_rpc(sess, operation, wire_prompt))
            operation.task.add_done_callback(self._observe_prompt_rpc)
            try:
                if sess.client.rpc_timeout_sec > 0:
                    response = await asyncio.wait_for(asyncio.shield(operation.task), timeout=sess.client.rpc_timeout_sec)
                else:
                    response = await asyncio.shield(operation.task)
            except asyncio.TimeoutError as exc:
                await self._stop_interrupted_prompt(session_id, operation)
                raise ACPResponseError("ACP call timed out waiting for session/prompt", code=-32000) from exc
            except asyncio.CancelledError:
                await self._stop_interrupted_prompt(session_id, operation)
                raise
            return response.result or {}
        finally:
            if operation.task is None:
                await self._finish_prompt_operation(session_id, operation)

    async def _run_prompt_rpc(
        self, sess: SandboxSessionHandle, operation: ActivePrompt, prompt: list[dict[str, Any]],
    ) -> ACPMessage:
        try:
            if operation.cancelled:
                raise ACPResponseError("Prompt cancelled before dispatch")
            rpc_params: dict[str, Any] = {
                "sessionId": sess.session_id,
                "prompt": prompt,
                "attemptId": operation.attempt_id,
                "generation": operation.generation,
            }
            response = await sess.client.call(
                "session/prompt", rpc_params, timeout_sec=0,
                on_response_received=operation.close_native_capture,
            )
            if operation.cancelled and not (
                isinstance(response.result, dict) and response.result.get("stopReason") == "cancelled"
            ):
                raise ACPResponseError("ACP prompt cancelled before its reply settled")
            if self._sessions.get(sess.session_id) is sess and self._active_prompts.get(sess.session_id) is operation:
                operation.publish_native_text(response.result)
            return response
        finally:
            await self._finish_prompt_operation(sess.session_id, operation)

    async def _finish_prompt_operation(self, session_id: str, operation: ActivePrompt) -> None:
        await self._retire_prompt_permissions(session_id, operation)
        if operation.stop_task is not None:
            await asyncio.gather(operation.stop_task, return_exceptions=True)
        if self._active_prompts.get(session_id) is operation:
            self._active_prompts.pop(session_id, None)
            await _publish_acp_bus_event(
                session_id,
                "prompt_settled",
                {
                    "type": "prompt_settled",
                    "session_id": session_id,
                    "attempt_id": operation.attempt_id,
                    "generation": operation.generation,
                    "cancelled": operation.cancelled,
                },
            )
            await self._broadcast_to_session(session_id, {
                "type": "prompt_settled", "session_id": session_id,
            })

    @staticmethod
    def _observe_prompt_rpc(task: asyncio.Task[ACPMessage]) -> None:
        if not task.cancelled():
            task.exception()

    async def _stop_interrupted_prompt(self, session_id: str, operation: ActivePrompt) -> None:
        if self._active_prompts.get(session_id) is not operation:
            return
        try:
            await self.cancel(session_id)
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            logger.warning("ACP sandbox interrupted prompt Stop could not be sent")

    async def _retire_prompt_permissions(self, session_id: str, operation: ActivePrompt) -> None:
        operation.cancelled = True
        async with self._ws_registry_lock:
            registry = self._ws_registry.get(session_id)
            for request_id in operation.permission_ids:
                pending = registry.pending_permissions.pop(request_id, None) if registry else None
                if pending is not None and pending.future is not None and not pending.future.done():
                    pending.future.set_result({"outcome": "cancelled"})
            operation.permission_ids.clear()

    async def cancel(
        self,
        session_id: str,
        *,
        attempt_id: str | None = None,
        generation: int | None = None,
    ) -> bool:
        operation = self._active_prompts.get(session_id)
        if operation is None:
            return False
        if attempt_id is not None and operation.attempt_id != attempt_id:
            return False
        if generation is not None and int(generation) > 0 and operation.generation != int(generation):
            return False
        operation.cancelled = True
        if operation.source_client is None:
            return True
        if operation.stop_task is None:
            operation.stop_task = asyncio.create_task(self._send_operation_stop(session_id, operation))
        await asyncio.shield(operation.stop_task)
        return True

    async def _send_operation_stop(self, session_id: str, operation: ActivePrompt) -> None:
        await self._retire_prompt_permissions(session_id, operation)
        await operation.source_client.notify(
            "session/cancel",
            {
                "sessionId": session_id,
                "attemptId": operation.attempt_id,
                "generation": operation.generation,
            },
        )

    async def close_session(self, session_id: str) -> None:
        async with self._session_lock(session_id):
            await await_cancellation_safe_cleanup(self._close_session(session_id))

    async def _close_session(self, session_id: str) -> None:
        sess = self._sessions.get(session_id)
        control = (
            self._control_record_from_handle(sess)
            if sess
            else await self._blocking(self._load_control_record, session_id)
        )
        if not sess and not control:
            return
        if sess:
            if sess.checkpoints is not None:
                await sess.checkpoints.stop(clear=True)
                sess.checkpoints = None
            operation = self._active_prompts.get(session_id)
            if operation is not None:
                await self._retire_prompt_permissions(session_id, operation)
            with contextlib.suppress(_ACP_SANDBOX_NONCRITICAL_EXCEPTIONS):
                await _call_session_close_with_fallback(sess.client, session_id)
            with contextlib.suppress(_ACP_SANDBOX_NONCRITICAL_EXCEPTIONS):
                await self._stop_transport(sess.client, sess.reader_task)
        run_id = str((control or {}).get("run_id") or "")
        sandbox_session_id = str((control or {}).get("sandbox_session_id") or "")
        ssh_port_raw = (control or {}).get("ssh_port")
        try:
            ssh_port = int(ssh_port_raw) if ssh_port_raw is not None else None
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            ssh_port = None
        if run_id:
            await self._release_backend(_sandbox_default.sandbox_service.cancel_run, run_id)
        if sandbox_session_id:
            await self._release_backend(_sandbox_default.sandbox_service.destroy_session, sandbox_session_id)
        if ssh_port:
            await self._release_ssh_port(ssh_port)
        self._sessions.pop(session_id, None)
        await self._close_session_websockets(session_id)
        self._updates.pop(session_id, None)
        self._clear_runtime_policy_session_state(session_id)
        await self._release_backend(self._delete_control_record, session_id)

    def pop_updates(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        updates = []
        queue = self._updates.get(session_id)
        if not queue:
            return updates
        for _ in range(min(limit, len(queue))):
            updates.append(queue.popleft())
        return updates

    async def verify_session_access(self, session_id: str, user_id: int) -> bool:
        """Verify that the given user owns the sandbox-backed ACP session."""
        control = await self._get_session_control_record(session_id)
        if not control:
            return False
        owner = control.get("user_id")
        if owner is None:
            return False
        try:
            return int(owner) == int(user_id)
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return False

    # -------------------------------------------------------------------------
    # SSH metadata
    # -------------------------------------------------------------------------
    async def get_ssh_info(self, session_id: str, user_id: int | None = None) -> tuple[str, int, str, str] | None:
        control = await self._get_session_control_record(session_id)
        if not control:
            return None
        owner = control.get("user_id")
        if user_id is not None and owner is not None:
            try:
                if int(owner) != int(user_id):
                    return None
            except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
                return None
        ssh_host = control.get("ssh_host")
        ssh_port = control.get("ssh_port")
        ssh_user = control.get("ssh_user")
        ssh_private_key = control.get("ssh_private_key")
        if not ssh_host or ssh_port is None or not ssh_user or not ssh_private_key:
            return None
        try:
            return str(ssh_host), int(ssh_port), str(ssh_user), str(ssh_private_key)
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return None

    def get_checkpoint_consumer(
        self, session_id: str, *, user_id: int, sandbox_session_id: str
    ) -> CheckpointConsumer | None:
        """Return only the live index belonging to this exact workspace."""
        sess = self._sessions.get(session_id)
        if sess and sess.user_id == user_id and sess.sandbox_session_id == sandbox_session_id:
            return sess.checkpoints
        return None

    async def get_session_metadata(self, session_id: str, user_id: int | None = None) -> dict[str, Any] | None:
        control = await self._get_session_control_record(session_id)
        if not control:
            return None
        owner = control.get("user_id")
        if user_id is not None and owner is not None:
            try:
                if int(owner) != int(user_id):
                    return None
            except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
                return None
        session_has_ssh = bool(control.get("ssh_user"))
        return {
            "sandbox_session_id": control.get("sandbox_session_id"),
            "sandbox_run_id": control.get("run_id"),
            "ssh_ws_url": f"/api/v1/acp/sessions/{session_id}/ssh" if session_has_ssh else None,
            "ssh_user": control.get("ssh_user"),
            "persona_id": control.get("persona_id"),
            "workspace_id": control.get("workspace_id"),
            "workspace_group_id": control.get("workspace_group_id"),
            "scope_snapshot_id": control.get("scope_snapshot_id"),
        }

    # -------------------------------------------------------------------------
    # WebSocket registry / permissions (adapted from ACPRunnerClient)
    # -------------------------------------------------------------------------

    async def respond_to_permission(
        self,
        session_id: str,
        request_id: str,
        approved: bool,
        batch_approve_tier: str | None = None,
        *,
        scope: str | None = None,
        attempt_id: str | None = None,
        generation: int | None = None,
    ) -> bool:
        registry = self._ws_registry.get(session_id)
        if not registry:
            logger.warning("No registry for session {} when responding to permission", session_id)
            return False

        pending = registry.pending_permissions.get(request_id)
        if not pending:
            logger.warning("Permission request {} not found for session {}", request_id, session_id)
            return False
        if attempt_id is not None and pending.attempt_id and pending.attempt_id != attempt_id:
            return False
        if generation is not None and int(generation) > 0 and pending.generation != int(generation):
            return False

        registry.pending_permissions.pop(request_id, None)
        operation = self._active_prompts.get(session_id)
        sess = self._sessions.get(session_id)
        if (operation is None or operation.cancelled or request_id not in operation.permission_ids
                or sess is None or sess.client is not operation.source_client):
            if pending.future is not None and not pending.future.done():
                pending.future.set_result({"outcome": "cancelled"})
            return False
        operation.permission_ids.discard(request_id)

        effective_scope = (scope or "").strip().lower()
        if approved and effective_scope == "session_exact":
            registry.exact_approved_hashes.add(
                _exact_tool_input_hash(pending.tool_name, pending.tool_arguments)
            )
        if approved and (batch_approve_tier or effective_scope == "session_tier"):
            tier_to_approve = batch_approve_tier or pending.tier
            if tier_to_approve:
                registry.batch_approved_tiers.add(tier_to_approve)
                logger.info("Batch-approved tier {} for session {}", tier_to_approve, session_id)

        outcome = "approved" if approved else "denied"
        if pending.future is not None and not pending.future.done():
            pending.future.set_result({"outcome": outcome})

        await _publish_acp_bus_event(
            session_id,
            "permission_response",
            {
                "type": "permission_response",
                "request_id": request_id,
                "session_id": session_id,
                "attempt_id": pending.attempt_id,
                "generation": pending.generation,
                "approved": bool(approved),
                "scope": effective_scope or ("session_tier" if batch_approve_tier else "once"),
            },
        )
        return True

    def _determine_permission_tier(self, tool_name: str) -> str:
        return determine_permission_tier(tool_name)

    async def _handle_notification(self, msg: ACPMessage, *, source_client: ACPStreamClient | None = None) -> None:
        if msg.method != "session/update":
            return
        params = msg.params or {}
        session_id = params.get("sessionId")
        if not session_id:
            return

        sess = self._sessions.get(session_id)
        if sess is None or sess.client is not source_client:
            return
        update = params.get("update")
        update = update if isinstance(update, dict) else {}
        kind = update.get("sessionUpdate") or params.get("type", "unknown")
        if kind == "agent_message_chunk":
            operation = self._active_prompts.get(session_id)
            if operation is None or operation.source_client is not source_client or operation.cancelled or operation.capture_closed or operation.task is None or operation.task.done():
                return
            content = update.get("content")
            if isinstance(content, dict) and content.get("type") == "text" and isinstance(content.get("text"), str):
                operation.capture_native_text(content["text"])

        self._updates[str(session_id)].append(bounded_session_update_payload(params))

        operation = self._active_prompts.get(session_id)
        prompt_active = bool(
            operation is not None and operation.source_client is source_client
            and operation.task is not None and not operation.task.done()
            and not operation.capture_closed
        )
        update_message = {
            "type": "update",
            "session_id": session_id,
            "update_type": kind,
            "prompt_active": prompt_active,
            "data": params,
        }
        seq = await _publish_acp_bus_event(
            session_id,
            str(kind),
            update_message,
            metadata={
                "attempt_id": operation.attempt_id if operation is not None else None,
                "generation": operation.generation if operation is not None else 0,
            },
        )
        if seq > 0:
            update_message["sequence"] = seq
        await self._broadcast_to_session(session_id, update_message)

    async def forward_session_control(
        self,
        session_id: str,
        *,
        mode: str,
        content: str,
        attempt_id: str | None = None,
        generation: int = 0,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """Forward a steer or redirect directive to the sandboxed ACP runner when supported."""
        sess = self._sessions.get(session_id)
        if sess is None or not sess.client.is_running:
            return {"forwarded": False, "delivery": "queued_for_next_turn"}
        method = "session/steer" if mode == "steer" else "session/redirect"
        params = {
            "sessionId": session_id,
            "content": content,
            "mode": mode,
            "attemptId": attempt_id,
            "generation": int(generation),
            "commandId": command_id,
        }
        try:
            resp = await sess.client.call(method, params, timeout_sec=15.0)
            return {"forwarded": True, "delivery": "runner_rpc", "result": resp.result}
        except ACPResponseError as exc:
            if _is_method_not_found_error(exc, method):
                return {"forwarded": False, "delivery": "queued_for_next_turn"}
            logger.warning("ACP sandbox {} forward failed for session {}: {}", method, session_id, exc)
            return {"forwarded": False, "delivery": "queued_for_next_turn", "error": str(exc)}

    async def _handle_request(self, msg: ACPMessage, *, source_client: ACPStreamClient | None = None) -> ACPMessage:
        if msg.method == "session/ask_user":
            params = msg.params or {}
            session_id = str(params.get("sessionId") or "")
            sess = self._sessions.get(session_id)
            operation = self._active_prompts.get(session_id)
            if (
                sess is None
                or sess.client is not source_client
                or operation is None
                or operation.source_client is not source_client
                or operation.cancelled
            ):
                return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": "cancelled"})
            from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
                get_acp_interactive_control_hub,
            )

            hub = get_acp_interactive_control_hub()
            try:
                pending_ask = hub.create_ask_user(
                    session_id=session_id,
                    question=str(params.get("question") or ""),
                    options=params.get("options") if isinstance(params.get("options"), list) else [],
                    allow_free_text=bool(params.get("allowFreeText", params.get("allow_free_text", True))),
                    multi_select=bool(params.get("multiSelect", params.get("multi_select", False))),
                    timeout_seconds=int(params.get("timeoutSeconds", params.get("timeout_seconds", 300))),
                    attempt_id=operation.attempt_id,
                    generation=operation.generation,
                )
            except ValueError as exc:
                return ACPMessage(jsonrpc="2.0", id=msg.id, error={"code": -32602, "message": str(exc)})
            card = pending_ask.to_wire_card()
            seq = await _publish_acp_bus_event(
                session_id,
                "ask_user_request",
                card,
                metadata={"attempt_id": operation.attempt_id, "generation": operation.generation},
            )
            if seq > 0:
                card["sequence"] = seq
            await self._persist_pending_decision(
                request_id=pending_ask.request_id,
                session_id=session_id,
                attempt_id=operation.attempt_id,
                generation=operation.generation,
                decision_kind="ask_user",
                tool_name="session/ask_user",
                payload=card,
            )
            await self._broadcast_to_session(session_id, card)
            outcome = await hub.wait_for_ask_user(pending_ask)
            await self._resolve_persisted_decision(
                pending_ask.request_id,
                status=str((outcome or {}).get("outcome") or "resolved"),
            )
            return ACPMessage(jsonrpc="2.0", id=msg.id, result=outcome)

        if msg.method != "session/request_permission":
            return ACPMessage(jsonrpc="2.0", id=msg.id, error={"code": -32601, "message": "method not found"})

        params = msg.params or {}
        session_id = params.get("sessionId", "")
        sess = self._sessions.get(session_id)
        operation = self._active_prompts.get(session_id)
        if sess is None or sess.client is not source_client or operation is None or operation.source_client is not source_client or operation.cancelled:
            return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "cancelled"}})
        tool_name = params.get("tool", {}).get("name", "unknown")
        tool_arguments = params.get("tool", {}).get("input", {})

        tier = self._determine_permission_tier(tool_name)
        registry = self._ws_registry.get(session_id)
        exact_hash = _exact_tool_input_hash(tool_name, tool_arguments)
        exact_input_approved = bool(registry and exact_hash in registry.exact_approved_hashes)
        batch_tier_approved = bool(registry and tier in registry.batch_approved_tiers)
        runtime_snapshot = await self._get_runtime_policy_snapshot(
            session_id,
            force_refresh=self._should_force_runtime_policy_refresh(tier=tier),
        )
        governance = await self.check_permission_governance(
            session_id,
            tool_name,
            tool_arguments,
            tier=tier,
        )
        permission_outcome = await self._permission_outcome(
            session_id=session_id,
            owner=sess.user_id,
            snapshot=runtime_snapshot,
            tool_name=tool_name,
            client_ip=operation.client_ip,
            tier=tier,
            batch_tier_approved=batch_tier_approved,
            governance=governance,
            exact_input_approved=exact_input_approved,
        )

        if self._sessions.get(session_id) is not sess or self._active_prompts.get(session_id) is not operation or operation.cancelled:
            return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "cancelled"}})

        pre_hook = await self._evaluate_tool_hooks(
            session_id,
            phase="pre_tool",
            tool_name=tool_name,
            tool_arguments=tool_arguments,
        )
        if not pre_hook.allowed:
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "outcome": {
                        "outcome": "denied",
                        "deny_reason": "hook_refused",
                        "hook_name": pre_hook.hook_name,
                        "refusal_reason": pre_hook.refusal_reason,
                    }
                },
            )

        if permission_outcome["action"] == "deny":
            outcome_payload: dict[str, Any] = {
                "outcome": "denied",
                "deny_reason": permission_outcome.get("deny_reason"),
                "policy_snapshot_fingerprint": permission_outcome.get("policy_snapshot_fingerprint"),
                "provenance_summary": permission_outcome.get("provenance_summary"),
            }
            if isinstance(governance, dict) and governance:
                outcome_payload["governance"] = governance
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": outcome_payload},
            )

        if permission_outcome["action"] == "approve":
            logger.debug("Auto-approving {} (runtime policy or exact grant)", tool_name)
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": {"outcome": "approved"}},
            )

        request_id = str(uuid.uuid4())
        pending = PendingPermission(
            request_id=request_id,
            session_id=session_id,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            acp_message_id=msg.id,
            tier=tier,
            attempt_id=operation.attempt_id,
            generation=operation.generation,
            approval_requirement=permission_outcome.get("approval_requirement"),
            governance_reason=permission_outcome.get("governance_reason"),
            deny_reason=permission_outcome.get("deny_reason"),
            provenance_summary=dict(permission_outcome.get("provenance_summary") or {}),
            runtime_narrowing_reason=permission_outcome.get("runtime_narrowing_reason"),
            policy_snapshot_fingerprint=permission_outcome.get("policy_snapshot_fingerprint"),
            future=asyncio.get_running_loop().create_future(),
        )

        async with self._ws_registry_lock:
            if session_id not in self._ws_registry:
                self._ws_registry[session_id] = SessionWebSocketRegistry(session_id=session_id)
            if self._sessions.get(session_id) is not sess or self._active_prompts.get(session_id) is not operation or operation.cancelled:
                return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "cancelled"}})
            self._ws_registry[session_id].pending_permissions[request_id] = pending
            operation.permission_ids.add(request_id)

        permission_message = {
            "type": "permission_request",
            "request_id": request_id,
            "session_id": session_id,
            "attempt_id": operation.attempt_id,
            "generation": operation.generation,
            "tool_name": tool_name,
            "tool_arguments": tool_arguments,
            "tier": tier,
            "approval_requirement": permission_outcome.get("approval_requirement"),
            "governance_reason": permission_outcome.get("governance_reason"),
            "provenance_summary": permission_outcome.get("provenance_summary"),
            "runtime_narrowing_reason": permission_outcome.get("runtime_narrowing_reason"),
            "policy_snapshot_fingerprint": permission_outcome.get("policy_snapshot_fingerprint"),
            "timeout_seconds": PERMISSION_TIMEOUT_SECONDS,
        }
        if isinstance(governance, dict) and governance:
            permission_message["governance"] = governance
        seq = await _publish_acp_bus_event(
            session_id,
            "permission_request",
            permission_message,
            metadata={"attempt_id": operation.attempt_id, "generation": operation.generation},
        )
        if seq > 0:
            permission_message["sequence"] = seq
        await self._persist_pending_decision(
            request_id=request_id,
            session_id=session_id,
            attempt_id=operation.attempt_id,
            generation=operation.generation,
            decision_kind="permission",
            tool_name=tool_name,
            payload=permission_message,
        )

        settled_status = "cancelled"
        try:
            await self._broadcast_to_session(session_id, permission_message)
            result = await asyncio.wait_for(
                pending.future,
                timeout=PERMISSION_TIMEOUT_SECONDS,
            )
            if self._sessions.get(session_id) is not sess or self._active_prompts.get(session_id) is not operation or operation.cancelled:
                result = {"outcome": "cancelled"}
            settled_status = str((result or {}).get("outcome") or "resolved")
            logger.info("Permission {} for tool {} result: {}", request_id, tool_name, result)
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": result},
            )
        except asyncio.TimeoutError:
            settled_status = "timeout"
            logger.warning("Permission request {} timed out for tool {}", request_id, tool_name)
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": {"outcome": "denied", "deny_reason": "permission_timeout"}},
            )
        finally:
            await self._resolve_persisted_decision(request_id, status=settled_status)
            operation.permission_ids.discard(request_id)
            async with self._ws_registry_lock:
                registry = self._ws_registry.get(session_id)
                if registry is not None and registry.pending_permissions.get(request_id) is pending:
                    registry.pending_permissions.pop(request_id, None)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    async def _reader_loop(self, run_id: str, q: asyncio.Queue, client: ACPStreamClient) -> None:
        try:
            while True:
                frame = await q.get()
                if not isinstance(frame, dict):
                    continue
                ftype = frame.get("type")
                if ftype in {"stdout", "stderr"}:
                    data_field = frame.get("data")
                    if not isinstance(data_field, str) or not data_field:
                        continue
                    if ftype == "stderr":
                        logger.debug("ACP sandbox stderr drained frame chars={}", len(data_field))
                        continue
                    enc = frame.get("encoding") or "utf8"
                    try:
                        raw = base64.b64decode(data_field) if enc == "base64" else data_field.encode("utf-8")
                    except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
                        raw = b""
                    if raw:
                        await client.feed_bytes(raw)
                elif ftype == "event" and frame.get("event") == "end":
                    return
        except asyncio.CancelledError:
            return
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"ACP sandbox reader loop error: {e}")
        finally:
            with contextlib.suppress(asyncio.CancelledError):
                await await_cancellation_safe_cleanup(client.close())

    async def _get_session_control_record(self, session_id: str) -> dict[str, Any] | None:
        async with self._session_lock(session_id):
            sess = self._sessions.get(session_id)
            if sess:
                return self._control_record_from_handle(sess)
            row: dict[str, Any] | None = await self._blocking(self._load_control_record, session_id)
            return row

    async def _attach_to_existing_session(self, control: dict[str, Any]) -> SandboxSessionHandle | None:
        session_id = str(control.get("id") or "")
        run_id = str(control.get("run_id") or "")
        sandbox_session_id = str(control.get("sandbox_session_id") or "")
        if not session_id or not run_id or not sandbox_session_id:
            return None
        try:
            user_id = int(control.get("user_id"))
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return None

        client, reader_task = await self._open_transport(run_id)
        capabilities = self._agent_capabilities
        try:
            await client.start()
            with contextlib.suppress(_ACP_SANDBOX_NONCRITICAL_EXCEPTIONS):
                init_result = await client.call(
                    "initialize",
                    {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": True, "writeTextFile": True},
                            "terminal": True,
                        },
                        "clientInfo": {
                            "name": "tldw-server",
                            "title": "TLDW Server",
                            "version": "0.1.0",
                        },
                    },
                )
                caps = init_result.result.get("agentCapabilities", {}) if init_result.result else {}
                if isinstance(caps, dict) and caps:
                    capabilities = caps
        except asyncio.CancelledError:
            await await_cancellation_safe_cleanup(self._stop_transport(client, reader_task))
            raise
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            await await_cancellation_safe_cleanup(self._stop_transport(client, reader_task))
            return None

        ssh_port_raw = control.get("ssh_port")
        try:
            ssh_port = int(ssh_port_raw) if ssh_port_raw is not None else None
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            ssh_port = None

        return SandboxSessionHandle(
            session_id=session_id,
            user_id=user_id,
            sandbox_session_id=sandbox_session_id,
            run_id=run_id,
            client=client,
            reader_task=reader_task,
            ssh_user=(str(control.get("ssh_user")) if control.get("ssh_user") is not None else None),
            ssh_host=(str(control.get("ssh_host")) if control.get("ssh_host") is not None else None),
            ssh_port=ssh_port,
            ssh_private_key=(
                str(control.get("ssh_private_key")) if control.get("ssh_private_key") is not None else None
            ),
            agent_capabilities=capabilities,
            persona_id=(str(control.get("persona_id")) if control.get("persona_id") is not None else None),
            workspace_id=(str(control.get("workspace_id")) if control.get("workspace_id") is not None else None),
            workspace_group_id=(
                str(control.get("workspace_group_id")) if control.get("workspace_group_id") is not None else None
            ),
            scope_snapshot_id=(
                str(control.get("scope_snapshot_id")) if control.get("scope_snapshot_id") is not None else None
            ),
        )

    async def _get_session(self, session_id: str, required: bool = True) -> SandboxSessionHandle | None:
        async with self._session_lock(session_id):
            sess = self._sessions.get(session_id)
            if sess:
                return sess
            control = await self._blocking(self._load_control_record, session_id)
            if control and not self._stopping:
                async with self._provisioning() as rollback:
                    restored = await self._attach_to_existing_session(control)
                    if restored is not None:
                        # Restoration owns only the local attachment, never the existing run.
                        rollback.push_async_callback(self._stop_transport, restored.client, restored.reader_task)
                        if restored.ssh_port is not None:
                            async with self._ssh_ports_lock:
                                if restored.ssh_port not in self._ssh_ports_in_use:
                                    self._ssh_ports_in_use.add(restored.ssh_port)
                                    rollback.push_async_callback(self._release_ssh_port, restored.ssh_port)
                        await self._blocking(self._store_control_record, restored)
                        self._ensure_running()
                        self._sessions[session_id] = restored
                        if restored.agent_capabilities:
                            self._agent_capabilities = restored.agent_capabilities
                        restored.checkpoints = CheckpointConsumer(
                            _sandbox_default.sandbox_service, restored.sandbox_session_id
                        )
                        rollback.push_async_callback(restored.checkpoints.stop, clear=True)
                        await restored.checkpoints.start(get_or_create_session_event_bus(session_id))
                        return restored

        if required:
            raise ACPResponseError("Unknown session")
        return None

    def _generate_ssh_keypair(self) -> tuple[str, str]:
        try:
            import asyncssh  # type: ignore

            key = asyncssh.generate_private_key("ssh-ed25519")
            priv = key.export_private_key().decode("utf-8")
            pub = key.export_public_key().decode("utf-8")
            return priv, pub
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            try:
                import shutil
                import subprocess  # nosec B404 - controlled fallback to local ssh-keygen binary
                import tempfile
                from pathlib import Path

                ssh_keygen = shutil.which("ssh-keygen")
                if not ssh_keygen:
                    raise ACPResponseError("ssh-keygen is unavailable")

                with tempfile.TemporaryDirectory(prefix="acp_ssh_key_") as tmpdir:
                    key_path = Path(tmpdir) / "id_ed25519"
                    subprocess.run(
                        [ssh_keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(key_path)],
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )  # nosec B603 - fixed argv, no shell, temp path is generated by the server
                    priv = key_path.read_text(encoding="utf-8")
                    pub = key_path.with_suffix(".pub").read_text(encoding="utf-8").strip()
                    return priv, pub
            except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS as e:
                raise ACPResponseError(f"Failed to generate SSH key: {e}") from e

    async def _allocate_ssh_port(self) -> int:
        async with self._ssh_ports_lock:
            for port in range(self.config.ssh_port_min, self.config.ssh_port_max + 1):
                if port in self._ssh_ports_in_use:
                    continue
                if not await self._blocking(self._port_available, self.config.ssh_host, port):
                    continue
                self._ssh_ports_in_use.add(port)
                return port
        raise ACPResponseError("No available SSH ports")

    async def _release_ssh_port(self, port: int) -> None:
        async with self._ssh_ports_lock:
            self._ssh_ports_in_use.discard(port)

    def _port_available(self, host: str, port: int) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, port))
                return True
        except _ACP_SANDBOX_NONCRITICAL_EXCEPTIONS:
            return False
