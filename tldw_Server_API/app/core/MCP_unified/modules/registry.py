"""
Module registry with health monitoring and circuit breaker support

Manages module lifecycle and provides intelligent routing with failover.
"""

import asyncio
import contextlib
import hashlib
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from os import getpid
from typing import Any, Optional
from uuid import uuid4

from loguru import logger

from ..tool_execution.canonical import TOOL_DEFINITION_MAX_BYTES, canonical_json_bytes
from .base import BaseModule, HealthStatus, ModuleConfig, ModuleHealth

WORKSPACE_PREVIEW_TOOLS = frozenset(
    (module_id, f"{module_id}.{operation}")
    for module_id in ("media", "notes")
    for operation in ("get", "search")
)


@dataclass(frozen=True, slots=True)
class WorkspaceToolDefinitionRevision:
    """Opaque publication identity and digest of one full native tool definition."""

    token: str
    definition_sha256: str


def _is_workspace_native(module_id: str, module_type: type[BaseModule]) -> bool:
    if (module_id, f"{module_id}.get") not in WORKSPACE_PREVIEW_TOOLS:
        return False
    # A native instance implies its driver module is already loaded.
    loaded = sys.modules.get(f"{__package__}.implementations.{module_id}_module")
    return loaded is not None and vars(loaded).get(f"{module_id.title()}Module") is module_type


def _workspace_definition_digest(module: BaseModule, definition: dict[str, Any]) -> str | None:
    metadata = definition.get("metadata")
    schema = definition.get("inputSchema")
    if (
        type(metadata) is not dict
        or metadata.get("readOnlyHint") is not True
        or any(metadata.get(flag, False) is not False for flag in (
            "write_capable", "is_write", "mutates_state", "destructiveHint",
        ))
        or type(schema) is not dict
        or schema.get("type") != "object"
        or type(schema.get("properties")) is not dict
        or type(schema.get("required")) is not list
        or any(type(key) is not str or key not in schema["properties"] for key in schema["required"])
        or type(definition.get("description")) is not str
    ):
        return None
    try:
        encoded = canonical_json_bytes(definition, max_bytes=TOOL_DEFINITION_MAX_BYTES)
    except (TypeError, ValueError, RecursionError):
        return None
    if BaseModule.is_write_tool_def(module, definition):
        return None
    return hashlib.sha256(encoded).hexdigest()


def _exception_type_name(error: BaseException) -> str:
    """Return safe exception metadata for logs without backend detail."""
    return type(error).__name__


class ModuleStatus(str, Enum):
    """Module registration status"""
    PENDING = "pending"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    DEGRADED = "degraded"
    INACTIVE = "inactive"
    ERROR = "error"

    @classmethod
    def from_health(cls, status: HealthStatus) -> "ModuleStatus":
        """Classify initial publication and monitored health consistently."""
        if status == HealthStatus.HEALTHY:
            return cls.ACTIVE
        if status == HealthStatus.DEGRADED:
            return cls.DEGRADED
        return cls.INACTIVE


@dataclass
class ModuleRegistration:
    """Module registration information"""
    module_id: str
    module_type: type[BaseModule]
    module_instance: Optional[BaseModule]
    config: ModuleConfig
    status: ModuleStatus
    registered_at: datetime
    last_health_check: Optional[datetime] = None
    error_message: Optional[str] = None
    capabilities: set[str] = field(default_factory=set)
    _lifecycle: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)
    _workspace_refresh: object | None = field(default=None, init=False, repr=False, compare=False)

    def is_operational(self) -> bool:
        """Check if module is operational"""
        return self.status in [ModuleStatus.ACTIVE, ModuleStatus.DEGRADED]


class ModuleRegistry:
    """
    Enhanced module registry with production features.

    Features:
    - Automatic health monitoring
    - Circuit breaker protection
    - Intelligent routing with failover
    - Module dependency management
    - Graceful degradation
    """

    def __init__(self, health_check_interval: int = 60):
        self._modules: dict[str, ModuleRegistration] = {}
        self._module_instances: dict[str, BaseModule] = {}
        self._lock = asyncio.Lock()
        self._health_check_interval = health_check_interval
        self._health_check_task: asyncio.Task[None] | None = None
        self._shutdown = False

        # Tool/Resource/Prompt to module mapping for fast lookup
        self._tool_registry: dict[str, str] = {}  # tool_name -> module_id
        self._resource_registry: dict[str, str] = {}  # resource_uri -> module_id
        self._prompt_registry: dict[str, str] = {}  # prompt_name -> module_id
        self._workspace_owner_pid = getpid()
        self._workspace_shutdowns = 0
        self._workspace_revisions: dict[
            tuple[str, str], tuple[BaseModule, tuple[int, int], WorkspaceToolDefinitionRevision]
        ] = {}

        logger.info("Module registry initialized")

    async def _snapshot_registrations(self) -> dict[str, ModuleRegistration]:
        async with self._lock:
            return dict(self._modules)

    def _registration_status_payload(self, module_id: str, registration: ModuleRegistration) -> dict[str, Any]:
        status = {
            "module_id": module_id,
            "status": registration.status.value,
            "registered_at": registration.registered_at.isoformat(),
            "last_health_check": registration.last_health_check.isoformat() if registration.last_health_check else None,
            "error_message": registration.error_message,
            "config": {
                "name": registration.config.name,
                "version": registration.config.version,
                "enabled": registration.config.enabled,
            },
        }

        if registration.module_instance:
            metrics = registration.module_instance.get_metrics()
            status["metrics"] = {
                "total_requests": metrics.total_requests,
                "error_rate": metrics.error_rate,
                "avg_latency_ms": metrics.avg_latency_ms,
            }

        return status

    async def start_health_monitoring(self):
        """Start background health monitoring task"""
        # Allow restarting after shutdown/cancel
        if self._health_check_task and self._health_check_task.done():
            self._health_check_task = None

        if self._health_check_task is None:
            self._shutdown = False
            self._health_check_task = asyncio.create_task(self._health_monitor_loop())
            logger.info("Health monitoring started")

    async def stop_health_monitoring(self):
        """Stop health monitoring"""
        self._shutdown = True
        if self._health_check_task:
            self._health_check_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._health_check_task
            logger.info("Health monitoring stopped")
        self._health_check_task = None

    async def _health_monitor_loop(self):
        """Background task to monitor module health"""
        while not self._shutdown:
            try:
                await self.check_all_health()
                await asyncio.sleep(self._health_check_interval)
            except Exception as e:
                logger.error(f"Error in health monitor loop ({_exception_type_name(e)})")
                await asyncio.sleep(10)  # Short delay on error

    async def register_module(
        self,
        module_id: str,
        module_type: type[BaseModule],
        config: ModuleConfig
    ) -> None:
        """
        Register a new module.

        Args:
            module_id: Unique module identifier
            module_type: Module class type
            config: Module configuration
        """
        async with self._lock:
            if module_id in self._modules:
                raise ValueError(f"Module {module_id} already registered")

            if self._workspace_shutdowns:
                raise RuntimeError("Module registry is shutting down")
            logger.info(f"Registering module: {module_id}")

            # Create registration entry
            registration = ModuleRegistration(
                module_id=module_id,
                module_type=module_type,
                module_instance=None,
                config=config,
                status=ModuleStatus.PENDING,
                registered_at=datetime.now(timezone.utc)
            )

            self._modules[module_id] = registration

        # Keep the ID reserved while module callbacks run outside the registry lock.
        async with registration._lifecycle:
            registration.status = ModuleStatus.INITIALIZING
            try:
                module = module_type(config)
                registration.module_instance = module
                await module.initialize()
                if not await self._update_registries(module_id, module):
                    # A drain can be cancelled before it takes ownership of this ID.
                    await self._remove_registration(registration)
            except asyncio.CancelledError:
                await self._remove_registration(registration)
                raise
            except Exception as e:
                logger.error(f"Module initialization failed: {module_id} ({_exception_type_name(e)})")
                logger.error(f"Failed to initialize module {module_id} ({_exception_type_name(e)})")
                registration.status = ModuleStatus.ERROR
                registration.error_message = str(e)

    async def _build_registry_mappings(
        self,
        module_id: str,
        module: BaseModule,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
        """Retry one concurrent catalogue change before publishing any part of the snapshot."""
        for _ in range(2):
            generation = getattr(module, "_capability_cache_generation", None)
            mappings = await self._discover_mappings(module_id, module)
            if generation == getattr(module, "_capability_cache_generation", None):
                return mappings
        raise RuntimeError("Module catalogue changed during discovery")

    async def _discover_mappings(
        self,
        module_id: str,
        module: BaseModule,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
        """Build tool/resource/prompt mappings for a module without mutating cache."""
        tool_registry: dict[str, str] = {}
        resource_registry: dict[str, str] = {}
        prompt_registry: dict[str, str] = {}

        tools = await module.get_tools()
        is_native = type(tools) is list and _is_workspace_native(module_id, type(module))
        workspace_digests: dict[str, str] = {}
        for tool in tools:
            tool_name = tool.get("name")
            if tool_name:
                if is_native and (module_id, tool_name) in WORKSPACE_PREVIEW_TOOLS:
                    if tool_name in tool_registry:
                        workspace_digests.pop(tool_name, None)
                    elif type(tool) is dict and type(tool_name) is str:
                        digest = _workspace_definition_digest(module, tool)
                        if digest is not None:
                            workspace_digests[tool_name] = digest
                tool_registry[tool_name] = module_id

        resources = await module.get_resources()
        for resource in resources:
            resource_uri = resource.get("uri")
            if resource_uri:
                resource_registry[resource_uri] = module_id

        prompts = await module.get_prompts()
        for prompt in prompts:
            prompt_name = prompt.get("name")
            if prompt_name:
                prompt_registry[prompt_name] = module_id

        return tool_registry, resource_registry, prompt_registry, workspace_digests

    async def _update_registries(self, module_id: str, module: BaseModule) -> bool:
        """Return whether the registry took ownership of the initialized instance."""
        async with self._lock:
            registration = self._modules.get(module_id)
        if registration is not None and registration.module_instance is module:
            health = await module.health_check()
        else:
            health = None
        state = (
            BaseModule._workspace_tool_definition_state(module)
            if _is_workspace_native(module_id, type(module))
            else None
        )
        try:
            tools, resources, prompts, digests = await self._build_registry_mappings(module_id, module)
        except Exception as e:
            # Dynamic providers can still answer lookups after initial discovery failed.
            logger.error(f"Failed to update registries for {module_id} ({_exception_type_name(e)})")
            tools, resources, prompts, digests = {}, {}, {}, {}

        async with self._lock:
            if (
                registration is None
                or health is None
                or self._modules.get(module_id) is not registration
                or registration.module_instance is not module
                or self._workspace_shutdowns
            ):
                return False
            self._module_instances[module_id] = module
            registration.last_health_check = datetime.now(timezone.utc)
            registration.status = ModuleStatus.from_health(health.status)
            # Keep inactive instances for health recovery without displacing a live provider.
            if not registration.is_operational():
                return True
            self._merge_tool_mappings_locked(tools)
            self._resource_registry.update(resources)
            self._prompt_registry.update(prompts)
            self._publish_workspace_revisions_locked(module_id, module, state, digests)
            return True

    def _retire_workspace_name_locked(self, name: str) -> None:
        if not isinstance(name, str):
            return
        module_id = str.partition(name, ".")[0]
        pair = (module_id, name)
        if pair in WORKSPACE_PREVIEW_TOOLS:
            self._workspace_revisions.pop(pair, None)
            registration = self._modules.get(module_id)
            if registration is not None:
                registration._workspace_refresh = None

    def _retire_workspace_module_locked(self, registration: ModuleRegistration) -> None:
        registration._workspace_refresh = None
        for pair in WORKSPACE_PREVIEW_TOOLS:
            if pair[0] == registration.module_id:
                self._workspace_revisions.pop(pair, None)

    def _merge_tool_mappings_locked(self, tools: dict[str, str]) -> None:
        for name, module_id in tools.items():
            if isinstance(name, str) and self._tool_registry.get(name) != module_id:
                self._retire_workspace_name_locked(name)
        self._tool_registry.update(tools)

    def _publish_workspace_revisions_locked(
        self,
        module_id: str,
        module: BaseModule,
        state: tuple[int, int] | None,
        digests: dict[str, str],
    ) -> None:
        if (
            self._workspace_shutdowns
            or state is None
            or getpid() != self._workspace_owner_pid
            or not _is_workspace_native(module_id, type(module))
            or state != BaseModule._workspace_tool_definition_state(module)
        ):
            return
        for name, digest in digests.items():
            self._workspace_revisions[module_id, name] = (
                module, state, WorkspaceToolDefinitionRevision(token=uuid4().hex, definition_sha256=digest),
            )

    @property
    def workspace_publication_available(self) -> bool:
        """Whether this worker can read its own live publication evidence."""
        return getpid() == self._workspace_owner_pid and not self._workspace_shutdowns

    async def snapshot_workspace_tool_definition_revisions(
        self,
    ) -> dict[tuple[str, str], WorkspaceToolDefinitionRevision]:
        """Read registry-local evidence only; no adapters or recovery discovery."""
        # A preloaded worker inherits both the evidence and potentially a held lock.
        if getpid() != self._workspace_owner_pid:
            return {}
        async with self._lock:
            if self._workspace_shutdowns:
                return {}
            return {
                (module_id, name): revision
                for (module_id, name), (module, state, revision) in self._workspace_revisions.items()
                if self._tool_registry.get(name) == module_id
                and self._is_current_operational_instance_locked(module_id, module)
                and _is_workspace_native(module_id, type(module))
                and state == BaseModule._workspace_tool_definition_state(module)
            }

    def _drop_mappings_locked(self, module_id: str) -> None:
        """Remove this owner's entries without replacing the maps held by live lookups."""
        for mapping in (self._tool_registry, self._resource_registry, self._prompt_registry):
            for key in [key for key, owner in mapping.items() if owner == module_id]:
                del mapping[key]

    async def unregister_module(self, module_id: str) -> None:
        """Wait only for the requested ID, keeping it reserved through shutdown."""
        async with self._lock:
            registration = self._modules.get(module_id)
            if registration is None:
                raise ValueError(f"Module {module_id} not found")
        async with registration._lifecycle:
            await self._remove_registration(registration)

    async def _remove_registration(self, registration: ModuleRegistration) -> None:
        """Retire a registration under its lifecycle lock before invoking shutdown."""
        module_id = registration.module_id
        async with self._lock:
            if self._modules.get(module_id) is not registration:
                return
            self._retire_workspace_module_locked(registration)
            self._drop_mappings_locked(module_id)
            self._module_instances.pop(module_id, None)
            registration.status = ModuleStatus.INACTIVE
            module = registration.module_instance
            registration.module_instance = None
        try:
            if module is not None:
                await module.shutdown()
        except Exception as e:
            logger.error(f"Error shutting down module {module_id} ({_exception_type_name(e)})")
        finally:
            async with self._lock:
                if self._modules.get(module_id) is registration:
                    del self._modules[module_id]

    async def get_module(self, module_id: str) -> Optional[BaseModule]:
        """Get a module by ID"""
        async with self._lock:
            registration = self._modules.get(module_id)
            if registration and registration.is_operational():
                return registration.module_instance
            return None

    async def get_all_modules(self) -> dict[str, BaseModule]:
        """Get all operational modules"""
        result = {}
        registrations = await self._snapshot_registrations()
        for module_id, registration in registrations.items():
            if registration.is_operational() and registration.module_instance:
                result[module_id] = registration.module_instance
        return result

    def _is_current_operational_instance_locked(
        self,
        module_id: str,
        module: BaseModule,
    ) -> bool:
        """Check operational registration identity while the registry lock is held."""

        registration = self._modules.get(module_id)
        return bool(
            registration is not None
            and registration.is_operational()
            and registration.module_instance is module
            and self._module_instances.get(module_id) is module
        )

    async def snapshot_registered_tool_names(self) -> dict[tuple[str, str], BaseModule]:
        """Read cached names and their module identities without calling adapters."""
        async with self._lock:
            return {
                (module_id, name): module
                for name, module_id in self._tool_registry.items()
                if isinstance(name, str)
                and (module := self._module_instances.get(module_id)) is not None
                and self._is_current_operational_instance_locked(module_id, module)
            }

    async def find_module_for_tool(
        self, tool_name: str, *, indexed_only: bool = False
    ) -> Optional[BaseModule]:
        """Resolve a live tool, optionally excluding discovery on an index miss."""
        return await self._find_provider(
            tool_name, self._tool_registry, lambda module: module.has_tool(tool_name), indexed_only=indexed_only
        )

    async def _find_provider(
        self,
        key: str,
        mapping: dict[str, str],
        provides: Callable[[BaseModule], Awaitable[bool]],
        *,
        indexed_only: bool = False,
    ) -> Optional[BaseModule]:
        """Check provider identity and availability again after each asynchronous probe."""
        is_tool = mapping is self._tool_registry
        async with self._lock:
            owner = mapping.get(key)
            observed = self._module_instances.get(owner) if owner is not None else None
            evidence = self._workspace_revisions.get((owner, key)) if is_tool and owner is not None else None
            live = owner is not None and observed is not None and self._is_current_operational_instance_locked(
                owner, observed,
            )

        if owner is not None:
            found = live and observed is not None and await provides(observed)
            async with self._lock:
                unchanged = mapping.get(key) == owner and self._module_instances.get(owner) is observed
                if unchanged and observed is not None and found and self._is_current_operational_instance_locked(
                    owner, observed,
                ):
                    return observed
                if unchanged and (not is_tool or self._workspace_revisions.get((owner, key)) is evidence):
                    mapping.pop(key, None)
                    if is_tool:
                        self._retire_workspace_name_locked(key)

        if indexed_only:
            return None

        async with self._lock:
            candidates = [
                (module_id, module)
                for module_id, module in self._module_instances.items()
                if self._is_current_operational_instance_locked(module_id, module)
            ]
        for module_id, module in candidates:
            if not await provides(module):
                continue
            async with self._lock:
                current = mapping.get(key)
                if current in (None, module_id) and self._is_current_operational_instance_locked(module_id, module):
                    if is_tool and current is None:
                        self._retire_workspace_name_locked(key)
                    mapping[key] = module_id
                    return module
        return None

    def get_module_id_for_tool(self, tool_name: str) -> Optional[str]:
        """Return module id mapped to a tool, if known."""
        return self._tool_registry.get(tool_name)

    async def refresh_module_registries(self, module_id: str) -> bool:
        """Rebuild cached tool/resource/prompt mappings for a registered module."""

        async with self._lock:
            registration = self._modules.get(module_id)
            module = registration.module_instance if registration and registration.is_operational() else None
            if module is None:
                return False
            ticket = None
            state = None
            if (
                not self._workspace_shutdowns
                and registration is not None
                and _is_workspace_native(module_id, type(module))
            ):
                self._retire_workspace_module_locked(registration)
                ticket = registration._workspace_refresh = object()
                state = BaseModule._workspace_tool_definition_state(module)

        try:
            tools, resources, prompts, digests = await self._build_registry_mappings(module_id, module)
        except Exception as e:
            logger.error(f"Failed to update registries for {module_id} ({_exception_type_name(e)})")
            return False

        async with self._lock:
            current = self._modules.get(module_id)
            if (
                current is None
                or not current.is_operational()
                or current.module_instance is not module
            ):
                return False
            publish_workspace = ticket is not None and current._workspace_refresh is ticket
            if publish_workspace:
                current._workspace_refresh = None
            # A stale evidence ticket does not veto the ordinary maps. Retire only
            # evidence whose mapping actually changes, not keys removed and re-added below.
            for _, name in WORKSPACE_PREVIEW_TOOLS:
                owner = self._tool_registry.get(name)
                next_owner = tools.get(name, owner if owner != module_id else None)
                if owner != next_owner:
                    self._retire_workspace_name_locked(name)
            self._drop_mappings_locked(module_id)
            self._tool_registry.update(tools)
            self._resource_registry.update(resources)
            self._prompt_registry.update(prompts)
            if publish_workspace:
                self._publish_workspace_revisions_locked(module_id, module, state, digests)
        return True

    async def find_module_for_resource(self, uri: str) -> Optional[BaseModule]:
        """Find a live resource provider."""
        return await self._find_provider(uri, self._resource_registry, lambda module: module.has_resource(uri))

    def get_module_id_for_resource(self, uri: str) -> Optional[str]:
        """Return module id for a resource uri, if cached."""
        return self._resource_registry.get(uri)

    async def find_module_for_prompt(self, name: str) -> Optional[BaseModule]:
        """Find a live prompt provider."""
        return await self._find_provider(name, self._prompt_registry, lambda module: module.has_prompt(name))

    def get_module_id_for_prompt(self, name: str) -> Optional[str]:
        """Return module id for a prompt name, if cached."""
        return self._prompt_registry.get(name)

    async def check_all_health(self) -> dict[str, ModuleHealth]:
        """Check health of all modules"""
        health_results = {}

        # Run health checks concurrently
        async with self._lock:
            instances = dict(self._module_instances)
            snapshot = {key: self._modules[key] for key in instances}
        tasks = {module_id: module.health_check() for module_id, module in instances.items()}

        if tasks:
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)

            for module_id, result in zip(tasks.keys(), results, strict=True):
                async with self._lock:
                    registration = self._modules.get(module_id)
                    if registration is None:
                        continue

                    if isinstance(result, BaseException):
                        health_results[module_id] = ModuleHealth(
                            status=HealthStatus.UNHEALTHY,
                            message=f"Health check failed: {str(result)}"
                        )
                        status = ModuleStatus.ERROR
                    else:
                        health_results[module_id] = result
                        status = ModuleStatus.from_health(result.status)

                    if (
                        registration is not snapshot[module_id]
                        or registration.module_instance is not instances[module_id]
                    ):
                        continue
                    was_operational = registration.is_operational()
                    registration.status = status
                    if isinstance(result, BaseException):
                        registration.error_message = str(result)
                    if registration.is_operational() != was_operational:
                        self._retire_workspace_module_locked(registration)
                    registration.last_health_check = datetime.now(timezone.utc)

        return health_results

    async def get_module_status(self, module_id: str) -> Optional[dict[str, Any]]:
        """Get detailed status for a module"""
        async with self._lock:
            registration = self._modules.get(module_id)
        if not registration:
            return None
        return self._registration_status_payload(module_id, registration)

    async def list_registrations(self) -> list[dict[str, Any]]:
        """List all module registrations"""
        snapshot = await self._snapshot_registrations()
        return [
            self._registration_status_payload(module_id, registration)
            for module_id, registration in snapshot.items()
        ]

    async def shutdown_all(self) -> None:
        """Shutdown all modules gracefully"""
        async with self._lock:
            self._workspace_shutdowns += 1
            self._workspace_revisions.clear()
            for registration in self._modules.values():
                registration._workspace_refresh = None
        try:
            await self._shutdown_all()
        finally:
            async with self._lock:
                self._workspace_shutdowns -= 1

    async def _shutdown_all(self) -> None:
        logger.info("Shutting down all modules")

        # Stop health monitoring first
        await self.stop_health_monitoring()

        # A registration may still be initializing. Its lifecycle lock orders
        # shutdown after that work, without delaying unrelated modules.
        snapshot = await self._snapshot_registrations()

        async def retire(registration: ModuleRegistration) -> None:
            async with registration._lifecycle:
                await self._remove_registration(registration)

        await asyncio.gather(*(retire(registration) for registration in snapshot.values()))

        logger.info("All modules shut down")

    async def execute_with_failover(
        self,
        primary_module_id: str,
        fallback_module_ids: list[str],
        operation: str,
        *args,
        **kwargs
    ) -> Any:
        """
        Execute an operation with automatic failover.

        Args:
            primary_module_id: Primary module to try
            fallback_module_ids: Fallback modules in order
            operation: Operation name to execute
            *args, **kwargs: Operation arguments

        Returns:
            Operation result

        Raises:
            Exception if all modules fail
        """
        errors = []

        # Try primary module
        module = await self.get_module(primary_module_id)
        if module:
            try:
                method = getattr(module, operation)
                return await module.execute_with_circuit_breaker(method, *args, **kwargs)
            except Exception as e:
                logger.warning(f"Primary module {primary_module_id} failed ({_exception_type_name(e)})")
                errors.append((primary_module_id, str(e)))

        # Try fallback modules
        for module_id in fallback_module_ids:
            module = await self.get_module(module_id)
            if module:
                try:
                    method = getattr(module, operation)
                    return await module.execute_with_circuit_breaker(method, *args, **kwargs)
                except Exception as e:
                    logger.warning(f"Fallback module {module_id} failed ({_exception_type_name(e)})")
                    errors.append((module_id, str(e)))

        # All modules failed
        error_msg = "All modules failed: " + "; ".join([f"{m}: {e}" for m, e in errors])
        raise Exception(error_msg)


# Singleton instance
_module_registry = None


def get_module_registry() -> ModuleRegistry:
    """Get or create module registry singleton"""
    global _module_registry
    if _module_registry is None:
        _module_registry = ModuleRegistry()
    return _module_registry


async def reset_module_registry() -> None:
    """Reset module registry singleton (used in tests)."""
    global _module_registry
    if _module_registry is not None:
        with contextlib.suppress(Exception):
            await _module_registry.shutdown_all()
    _module_registry = None


async def register_module(
    module_id: str,
    module_type: type[BaseModule],
    config: ModuleConfig
) -> None:
    """Convenience function to register a module"""
    registry = get_module_registry()
    await registry.register_module(module_id, module_type, config)
