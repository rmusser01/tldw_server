"""Minimal-test router group.

These routers are force-included under MINIMAL_TEST_APP to keep lightweight
integration tests working without importing the broader endpoint surface.
"""

from __future__ import annotations

from collections.abc import Iterable

from loguru import logger

from tldw_Server_API.app.api.v1.router_groups.admin import iter_admin_router_specs
from tldw_Server_API.app.api.v1.router_groups.conditional import (
    ImportedRouterSpec,
    append_imported_router_spec,
)
from tldw_Server_API.app.api.v1.router_groups.content import (
    AUDIO_JOBS_ROUTER,
    KANBAN_ROUTER_NAMES,
    iter_content_router_specs,
)
from tldw_Server_API.app.api.v1.router_groups.core import iter_core_router_specs
from tldw_Server_API.app.api.v1.router_groups.selection import (
    RouterSpecOverride,
    select_router_specs_by_name,
)
from tldw_Server_API.app.api.v1.router_groups.spec import RouterSpec
from tldw_Server_API.app.core.testing import (
    audio_imports_enabled_for_runtime,
)
from tldw_Server_API.app.core.testing import (
    env_flag_enabled as _env_flag_enabled,
)
from tldw_Server_API.app.core.testing import (
    is_explicit_pytest_runtime as _is_explicit_pytest_runtime,
)

_MINIMAL_CONTEXT = "in minimal test app"
REQUIRED_ROUTER_SKIP_EXCEPTIONS: tuple[type[Exception], ...] = ()
MINIMAL_REQUIRED_ROUTER_NAMES = (
    "health",
    "monitoring",
    "auth",
    "research",
    "research_runs",
    "research_workspace",
    "paper_search",
    "chat",
    "chat_loop",
    "chat_macros",
    "conversations_alias",
    "characters",
    "character_memory",
    "character_chat_sessions",
    "character_messages",
    "workspace_migrations",
    "workspace_study_outputs",
    "workspace_research_runs",
    "workspace_data_tables",
    "workspaces",
    "workspace_memberships",
    "service_prompts",
    "rpg",
    "admin",
    "billing",
    "workspace_eligibility",
    "calendar",
)
MINIMAL_REQUIRED_ROUTER_OVERRIDES = {
    name: RouterSpecOverride(skip_exceptions=REQUIRED_ROUTER_SKIP_EXCEPTIONS) for name in MINIMAL_REQUIRED_ROUTER_NAMES
}


def iter_minimal_test_router_specs() -> Iterable[RouterSpec]:
    """Yield the always-included minimal-test router specs."""
    canonical_specs = (
        *iter_core_router_specs(),
        *iter_content_router_specs(),
        *iter_admin_router_specs(),
    )
    return select_router_specs_by_name(
        canonical_specs,
        MINIMAL_REQUIRED_ROUTER_NAMES,
        overrides=MINIMAL_REQUIRED_ROUTER_OVERRIDES,
    )


def _audio_jobs_imports_enabled_for_runtime() -> bool:
    return not _is_explicit_pytest_runtime() or _env_flag_enabled("MINIMAL_TEST_INCLUDE_AUDIO_JOBS")


# Canonical keys in registration order. The audio jobs switch is independent.
_AUDIO_NAMES = (
    "audio",
    "audio_websocket",
    "audio_realtime",
    "audio_realtime_websocket",
    "realtime_compat",
)
_OPTIONAL_NAMES = (
    "llm_providers",
    "mlx",
    "llamacpp",
    "llamacpp_public",
    "messages",
    "messages_public",
    "vector_stores",
    "embeddings",
    "media_embeddings",
    *_AUDIO_NAMES,
    "media",
    "media_ingest_jobs",
    "audio_jobs",
    "chunking_templates",
    "prompts",
    "claims",
    "prompt_studio_websocket",
    "rag_unified",
    "text2sql",
    "feedback",
    "vlm",
    "rag_health",
    "consent",
    "outputs_templates",
    "outputs",
    "collections_feeds",
    "collections_websub",
    "collections_websub_callback",
    "slack",
    "discord",
    "telegram",
    "files",
    "storage",
    "data_tables",
    "reading_highlights",
    "items",
    "reminders",
    "integrations_control_plane",
    "scheduled_tasks_control_plane",
    "notifications",
    "chatbooks",
    "workflows",
    "chat_workflows",
    "scheduler_workflows",
    "evaluations",
    "sharing",
    "prototype_workspaces",
    "personalization",
    "personal-context",
    "companion",
    "guardian_controls",
    "family_wizard",
    "self_monitoring",
    "buddies",
    "persona",
    "archetype_endpoints",
    "notes_semantic_index",
    "notes",
    "web_clipper",
    "skills",
    "translate",
    "slides",
    *KANBAN_ROUTER_NAMES,
    "flashcards",
    "quizzes",
    "study_suggestions",
    "writing",
    "writing_manuscripts",
    "email",
    "jobs_owned",
    "jobs_admin",
    "audit",
    "config_info",
    "config_admin",
    "admin",
    "orgs",
    "org_invites",
    "resource_governor",
    "users",
    "user_keys",
    "shared_keys_scoped",
    "mcp_unified",
    "mcp_catalogs",
    "mcp_hub",
    "privileges",
    "tools",
    "acp",
    "acp_schedules",
    "acp_triggers",
    "acp_permissions",
    "acp_multiplex",
    "agent_orchestration",
    "agent_lessons",
    "setup",
    "metrics",
    "authnz_debug",
    "sandbox",
)

# Preserve minimal diagnostics and OpenAPI aliases without copying import targets.
_DISPLAY_NAMES = {
    "llm_providers": "llm providers",
    "vector_stores": "vector-stores",
    "audio_websocket": "audio-websocket",
    "media_ingest_jobs": "media-ingest-jobs",
    "audio_jobs": "audio-jobs",
    "chunking_templates": "chunking templates",
    "archetype_endpoints": "archetype",
    "web_clipper": "web clipper",
    "writing_manuscripts": "manuscripts",
    "mcp_unified": "mcp_unified_endpoint",
    "mcp_catalogs": "mcp_catalogs_manage",
    "mcp_hub": "mcp_hub_management",
    "acp": "ACP",
    "acp_schedules": "ACP schedules",
    "acp_triggers": "ACP triggers",
    "acp_permissions": "ACP permissions",
    "acp_multiplex": "ACP multiplex",
}
_TAG_OVERRIDES = {
    "audio_websocket": ("audio-ws",),
    "mcp_catalogs": ("mcp-catalogs",),
}
# Other optional routers are force-included regardless of the full app's policy.
_POLICY_GATED = {
    *_AUDIO_NAMES,
    *KANBAN_ROUTER_NAMES,
    "media",
    "media_ingest_jobs",
    "audio_jobs",
    "personal-context",
    "jobs_owned",
    "setup",
}
_OPTIONAL_OVERRIDES = {
    name: RouterSpecOverride(
        name=_DISPLAY_NAMES.get(name),
        tags=_TAG_OVERRIDES.get(name),
        route_key=None if name in _POLICY_GATED else "",
        default_stable=True,
        skip_context=_MINIMAL_CONTEXT,
    )
    for name in _OPTIONAL_NAMES
    # The evaluation factory has its own exception policy and no skip context.
    if name != "evaluations"
}


def _append_available_admin(specs: list[RouterSpec], admin: RouterSpec) -> None:
    """Prefer the canonical admin package, falling back only for a missing optional target."""
    candidates = [admin]
    append_imported_router_spec(
        candidates,
        ImportedRouterSpec(
            import_path="tldw_Server_API.app.api.v1.endpoints.admin.admin_byok",
            log_name="admin_byok",
            prefix="/api/v1/admin",
            tags=("admin",),
            skip_context=_MINIMAL_CONTEXT,
        ),
    )
    for candidate in candidates:
        try:
            candidate.resolve_router()
        except candidate.skip_exceptions as exc:
            logger.debug(f"Skipping {candidate.name} router {candidate.skip_context}: {exc}")
            continue
        specs.append(candidate)
        return


def iter_minimal_optional_router_specs() -> Iterable[RouterSpec]:
    """Select optional lazy routers in minimal order with independent audio opt-ins."""
    audio = audio_imports_enabled_for_runtime()
    jobs = _audio_jobs_imports_enabled_for_runtime()
    canonical = [*iter_core_router_specs(), *iter_content_router_specs(), *iter_admin_router_specs()]
    if jobs and not audio:
        # The content group omits all audio descriptors when audio is disabled.
        append_imported_router_spec(canonical, AUDIO_JOBS_ROUTER)
    if not jobs:
        logger.info("Skipping audio-jobs router in minimal test app (set MINIMAL_TEST_INCLUDE_AUDIO_JOBS=1 to enable)")

    names = [name for name in _OPTIONAL_NAMES if (audio or name not in _AUDIO_NAMES) and (jobs or name != "audio_jobs")]
    specs: list[RouterSpec] = []
    for spec in select_router_specs_by_name(canonical, names, overrides=_OPTIONAL_OVERRIDES):
        if spec.name == "admin":
            _append_available_admin(specs, spec)
        else:
            specs.append(spec)
    return specs
