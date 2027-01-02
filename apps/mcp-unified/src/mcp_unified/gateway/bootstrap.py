"""Profile bootstrap helpers for standalone MCP gateway runtimes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from mcp_unified.gateway.lifecycle import GatewayExternalRuntimeLifecycleConfig
from mcp_unified.gateway.profiles import GatewayProfileManager, GatewayProfileStoreMetadata
from mcp_unified.interfaces.storage import AuditStore, ProfileAssignmentStore, ProfileStore
from mcp_unified.policy_grants import PolicyGrantStore
from mcp_unified.profiles.models import MCPProfile
from mcp_unified.profiles.presets import duplicate_builtin_preset
from mcp_unified.profiles.resolver import AssignmentBackedProfileResolver
from mcp_unified.profiles.store import (
    InMemoryProfileAssignmentStore,
    InMemoryProfileStore,
    ProfileAlreadyExistsError,
)

from .external_runtime_adapter import ExternalRuntimeGatewayRuntime
from .profile_runtime import ProfileAwareGatewayRuntime
from .runtime import GatewayRuntime

if TYPE_CHECKING:
    from mcp_unified.gateway.admin_auth import GatewayAdminAuthConfig
    from mcp_unified.gateway.credential_grants import GatewayCredentialGrantManager
    from mcp_unified.gateway.external_registry import GatewayExternalRegistryManager
    from mcp_unified.gateway.external_runtime import GatewayExternalRuntimeManager


@dataclass(frozen=True, slots=True)
class GatewayProfileBootstrap:
    """Result of preparing a profile-aware standalone gateway runtime."""

    runtime: GatewayRuntime
    profile_store: ProfileStore
    assignment_store: ProfileAssignmentStore
    audit_store: AuditStore | None
    profile_manager: GatewayProfileManager
    store_metadata: GatewayProfileStoreMetadata
    default_profile_id: str | None
    seeded_profile_ids: tuple[str, ...]
    external_registry_manager: GatewayExternalRegistryManager | None = None
    external_runtime_manager: GatewayExternalRuntimeManager | None = None
    external_runtime_lifecycle: GatewayExternalRuntimeLifecycleConfig | None = None
    credential_grant_manager: GatewayCredentialGrantManager | None = None
    admin_auth: GatewayAdminAuthConfig | None = None
    policy_grant_store: PolicyGrantStore | None = None
    _owned_stores: ExitStack = field(default_factory=ExitStack, repr=False, compare=False)

    def close(self) -> None:
        """Dispose stores created for this bootstrap once, leaving supplied stores alone."""
        self._owned_stores.close()

    async def aclose(self) -> None:
        """Close the configured SQLite engines without blocking the event loop."""
        await asyncio.to_thread(self.close)


async def bootstrap_profile_gateway(
    backend: GatewayRuntime,
    *,
    profile_store: ProfileStore | None = None,
    assignment_store: ProfileAssignmentStore | None = None,
    audit_store: AuditStore | None = None,
    store_metadata: GatewayProfileStoreMetadata | None = None,
    profiles: Iterable[MCPProfile | Mapping[str, Any]] | None = None,
    default_profile_id: str | None = None,
    default_preset_id: str | None = None,
    external_registry_manager: GatewayExternalRegistryManager | None = None,
    external_runtime_manager: GatewayExternalRuntimeManager | None = None,
    external_runtime_lifecycle: GatewayExternalRuntimeLifecycleConfig | None = None,
    credential_grant_manager: GatewayCredentialGrantManager | None = None,
    admin_auth: GatewayAdminAuthConfig | None = None,
    policy_grant_store: PolicyGrantStore | None = None,
) -> GatewayProfileBootstrap:
    """Seed profile data and return a profile-aware gateway runtime."""

    store = profile_store if profile_store is not None else InMemoryProfileStore()
    assignments = (
        assignment_store
        if assignment_store is not None
        else InMemoryProfileAssignmentStore()
    )
    metadata = (
        store_metadata if store_metadata is not None else GatewayProfileStoreMetadata(kind="memory", persistent=False)
    )
    validated_profiles = [_validate_profile(profile) for profile in profiles or ()]
    for configured in validated_profiles:
        if configured.id == default_preset_id:
            raise ValueError(
                f"Cannot seed MCP profile preset '{default_preset_id}': "
                f"profile id '{configured.id}' already exists in the configured profiles"
            )

    seeded_profile_ids: tuple[str, ...] = ()
    resolved_default_profile_id = default_profile_id
    if default_preset_id is not None:
        resolved_default_profile_id = default_profile_id or default_preset_id
        preset_profile = duplicate_builtin_preset(default_preset_id, profile_id=default_preset_id)
        for _ in range(2):
            try:
                await store.create_profile(preset_profile)
            except ProfileAlreadyExistsError as exc:
                # Another startup may have seeded this profile. Keep its edits even
                # if the bundled preset has since moved to a newer version.
                existing = await store.get_profile(default_preset_id)
                if existing is None:
                    continue
                if (
                    existing.preset_id != default_preset_id
                    or existing.provenance.get("source") != "builtin_preset"
                    or existing.provenance.get("preset_id") != default_preset_id
                    or existing.provenance.get("duplicated") is not True
                ):
                    raise ValueError(
                        f"Cannot seed MCP profile preset '{default_preset_id}': "
                        f"profile id '{default_preset_id}' already exists without matching preset provenance"
                    ) from exc
                break
            else:
                seeded_profile_ids = (preset_profile.id,)
                break
        else:
            raise RuntimeError(
                f"Cannot seed MCP profile preset '{default_preset_id}': "
                f"profile id '{default_preset_id}' was concurrently deleted during bootstrap"
            )

    for configured in validated_profiles:
        await store.upsert_profile(configured)

    resolver = AssignmentBackedProfileResolver(
        store,
        assignment_store=assignments,
        fallback_default_profile_id=resolved_default_profile_id,
    )
    resolved_backend: GatewayRuntime = backend
    if external_runtime_manager is not None:
        resolved_backend = ExternalRuntimeGatewayRuntime(
            external_runtime_manager=external_runtime_manager,
            base_runtime=backend,
        )
    runtime = ProfileAwareGatewayRuntime(
        resolved_backend,
        profile_resolver=resolver,
        policy_grant_store=policy_grant_store,
    )
    profile_manager = GatewayProfileManager(
        profile_store=store,
        assignment_store=assignments,
        audit_store=audit_store,
        fallback_default_profile_id=resolved_default_profile_id,
        store_metadata=metadata,
    )
    return GatewayProfileBootstrap(
        runtime=runtime,
        profile_store=store,
        assignment_store=assignments,
        audit_store=audit_store,
        profile_manager=profile_manager,
        store_metadata=metadata,
        default_profile_id=resolved_default_profile_id,
        seeded_profile_ids=seeded_profile_ids,
        external_registry_manager=external_registry_manager,
        external_runtime_manager=external_runtime_manager,
        external_runtime_lifecycle=external_runtime_lifecycle,
        credential_grant_manager=credential_grant_manager,
        admin_auth=admin_auth,
        policy_grant_store=policy_grant_store,
    )


async def build_profile_gateway_runtime(
    backend: GatewayRuntime,
    *,
    profile_store: ProfileStore | None = None,
    profiles: Iterable[MCPProfile | Mapping[str, Any]] | None = None,
    default_profile_id: str | None = None,
    default_preset_id: str | None = None,
) -> ProfileAwareGatewayRuntime:
    """Return only the profile-aware runtime for simple gateway callers."""

    bootstrap = await bootstrap_profile_gateway(
        backend,
        profile_store=profile_store,
        profiles=profiles,
        default_profile_id=default_profile_id,
        default_preset_id=default_preset_id,
    )
    return cast(ProfileAwareGatewayRuntime, bootstrap.runtime)


def _validate_profile(profile: MCPProfile | Mapping[str, Any]) -> MCPProfile:
    """Return a validated caller-owned profile model for storage."""

    if isinstance(profile, MCPProfile):
        return profile.model_copy(deep=True)
    return MCPProfile.model_validate(profile)


__all__ = [
    "GatewayProfileBootstrap",
    "bootstrap_profile_gateway",
    "build_profile_gateway_runtime",
]
