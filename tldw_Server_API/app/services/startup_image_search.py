"""Image-search dependencies owned by the existing application lifespan."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.http_client import create_async_client
from tldw_Server_API.app.core.Image_Search.admission import check_governor_topology
from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings
from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError
from tldw_Server_API.app.core.Image_Search.providers import custom_http, serpapi, tineye


def _verify_trace_privacy(app: Any) -> None:
    """External instrumentation must not silently bypass image exclusions."""
    native = getattr(app, "_native_telemetry", None)
    config = getattr(app, "_telemetry", None)
    if native is not None or config is not None:
        owned = getattr(app, "_tldw_native_image_exclusion", None)
        if (
            not isinstance(config, dict)
            or not callable(owned)
            or config.get("exclude") is not owned
            or getattr(native, "config", None) is not config
        ):
            raise ValueError("Image search unavailable: native tracing exclusions are not verified")
    instrumented = any(
        getattr(app, name, False)
        for name in (
            "_is_instrumented_by_opentelemetry",
            "_instrumented_by_opentelemetry",
            "_tldw_otel_fastapi_instrumented",
        )
    ) or any(
        getattr(getattr(middleware, "cls", None), "__module__", "").startswith("opentelemetry.instrumentation")
        for middleware in getattr(app, "user_middleware", [])
    )
    if instrumented and not getattr(app, "_tldw_otel_image_exclusions", False):
        raise ValueError("Image search unavailable: tracing exclusions are not verified")


async def initialize_image_search(app: Any, db_pool: Any) -> None:
    """Build before MCP initialization and worker bootstrap; never own a governor."""
    settings = load_image_search_settings()
    if settings is None:
        return
    from tldw_Server_API.app.core.Metrics.telemetry import configure_native_image_exclusions

    configure_native_image_exclusions(app)
    _verify_trace_privacy(app)
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import managed_media_db_for_owner
    from tldw_Server_API.app.core.AuthNZ.repos.rbac_repo import AuthnzRbacRepo
    from tldw_Server_API.app.core.DB_Management.image_search_staging import StagingDAL
    from tldw_Server_API.app.core.Image_Search.service import ImageSearchService
    from tldw_Server_API.app.core.Image_Search.staging import StagingService
    from tldw_Server_API.app.core.MCP_unified.auth.authnz_rbac import Action, AuthNZRBAC, Resource
    from tldw_Server_API.app.core.Storage import get_storage_backend

    app.state.image_search_clients = []
    try:
        for _ in range(2):
            app.state.image_search_clients.append(create_async_client(timeout=60, trust_env=False))
        source, provider = app.state.image_search_clients
        storage = get_storage_backend()
        staging = None
        if settings.private_submission == "staged":
            if settings.staging_base_url is None:
                raise ImageSearchError("staging_unavailable", "Image staging is unavailable")
            staging_dal = StagingDAL(db_pool)
            await staging_dal.validate_schema()
            staging = StagingService(
                storage,
                staging_dal,
                settings.staging_base_url,
                topology="single_worker" if settings.single_worker else "distributed",
                private_submission="staged",
            )
        rbac = AuthNZRBAC(db_pool)
        roles_repo = AuthnzRbacRepo(client_id="image_search")

        async def authorize(operation, context):
            return await rbac.check_permission(context.user_id, Resource.TOOL, Action.EXECUTE, f"web.image_{operation}")

        async def roles_for_user(user_id):
            rows = await asyncio.to_thread(roles_repo.get_user_roles, int(user_id))
            return frozenset(row["name"] for row in rows)

        def capabilities():
            facts = {}
            for key, config in settings.backends.items():
                if config.provider == "custom_http":
                    value = custom_http.get_cached_capabilities(client=provider, config=config, now=time.monotonic())
                elif config.provider == "tineye":
                    value = tineye.capabilities()
                else:
                    value = serpapi.capabilities(config.provider)
                if value is not None:
                    facts[key] = value
            return facts

        service = ImageSearchService(
            backends=settings.backends,
            defaults=settings.defaults,
            adapters={
                key: (
                    custom_http
                    if config.provider == "custom_http"
                    else tineye if config.provider == "tineye" else serpapi
                ).search
                for key, config in settings.backends.items()
            },
            capabilities=capabilities,
            governor=app.state.rg_governor,
            policy_loader=lambda: app.state.rg_policy_loader,
            source_client=source,
            provider_client=provider,
            storage=storage,
            media_db_factory=lambda context: managed_media_db_for_owner(int(context.user_id)),
            authorize=authorize,
            roles_for_user=roles_for_user,
            service_limits=settings.image_limits(),
            single_worker=settings.single_worker,
            private_submission=settings.private_submission,
            staging=staging,
        )
        service._check_policies()
        async with asyncio.timeout(60):
            await check_governor_topology(service.governor, single_worker=settings.single_worker)
        app.state.image_search_settings = settings
        app.state.image_search_service = service
        app.state.image_search_staging = staging
        await refresh_image_search_capabilities(app)
        from tldw_Server_API.app.services.startup_rollback import on_startup_failure

        on_startup_failure(close_image_search, app)
    except BaseException as exc:
        await close_image_search(app)
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise ValueError("Image search runtime is unavailable") from None


async def refresh_image_search_capabilities(app: Any) -> None:
    """Refresh expired custom facts only, with one bounded maintenance budget."""
    settings = app.state.image_search_settings
    try:
        async with asyncio.timeout(60):
            for config in settings.backends.values():
                if config.provider == "custom_http":
                    try:
                        await custom_http.get_capabilities(
                            client=app.state.image_search_service.provider_client,
                            config=config,
                            now=time.monotonic(),
                        )
                    except ImageSearchError:
                        logger.warning("Image backend capabilities unavailable")
    except TimeoutError:
        logger.warning("Image capability refresh deadline exceeded")


async def close_image_search(app: Any) -> None:
    """Close dedicated clients even when worker bootstrap was skipped or failed."""
    clients = getattr(app.state, "image_search_clients", ())
    if not clients:
        return

    async def close_all():
        for client in clients:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001 - preserve original startup/shutdown failure without raw diagnostics
                logger.warning("Image client cleanup failed")

    cleanup = asyncio.create_task(close_all())
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            continue
    cleanup.result()
    app.state.image_search_clients = []
    app.state.image_search_service = None
    app.state.image_search_staging = None
    app.state.image_search_settings = None
