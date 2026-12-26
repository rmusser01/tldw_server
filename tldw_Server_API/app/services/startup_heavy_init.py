"""
Heavy startup initialization helpers extracted from the application lifespan.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger

from tldw_Server_API.app.core.config_sections.auth import load_auth_config
from tldw_Server_API.app.services.startup_rollback import (
    acquiring_startup_resource,
    on_startup_failure,
    own_startup_task,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamaCppConfig

_STARTUP_GUARD_EXCEPTIONS = (
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


@dataclass
class HeavyStartupHandles:
    """Long-lived startup resources that still require coordinated shutdown."""

    mcp_server: Any | None = None
    provider_manager: Any | None = None
    request_queue: Any | None = None


async def start_heavy_initializations(
    app: Any,
    *,
    route_enabled: Callable[[str], bool],
    defer_heavy: bool,
) -> HeavyStartupHandles:
    """Run heavy startup inline or schedule it in the background."""
    handles = HeavyStartupHandles()
    if defer_heavy:
        bg_tasks = getattr(app.state, "bg_tasks", None)
        if bg_tasks is None:
            bg_tasks = {}
            app.state.bg_tasks = bg_tasks
        deferred_task = asyncio.create_task(
            run_heavy_initializations(
                app,
                handles=handles,
                route_enabled=route_enabled,
                deferred=True,
            )
        )
        bg_tasks["deferred_startup"] = deferred_task
        own_startup_task(deferred_task, initializes_resources=True)
        on_startup_failure(bg_tasks.pop, "deferred_startup", None)
    else:
        await run_heavy_initializations(
            app,
            handles=handles,
            route_enabled=route_enabled,
            deferred=False,
        )
    return handles


async def run_heavy_initializations(
    app: Any,
    *,
    handles: HeavyStartupHandles,
    route_enabled: Callable[[str], bool],
    deferred: bool,
) -> None:
    """Run the existing heavy startup sequence in the current order."""
    if deferred:
        logger.info("Deferred startup: beginning non-critical initializations in background")
    await _init_local_llm_manager(app, route_enabled, deferred=deferred)
    handles.mcp_server = await _init_mcp_server(app, deferred=deferred)
    handles.provider_manager = await _init_provider_manager(deferred=deferred)
    handles.request_queue = await _init_request_queue(deferred=deferred)
    await _init_rate_limiter(deferred=deferred)
    await _init_tts_service(deferred=deferred)
    await _init_chunking_templates(deferred=deferred)
    await _init_embeddings_dim_check(deferred=deferred)
    if deferred:
        logger.info("Deferred startup: completed non-critical initializations")


def _llamacpp_handler_config() -> LlamaCppConfig | None:
    """Build the llama.cpp handler config from config.py's plain settings, or None."""
    from tldw_Server_API.app.core.config import get_llamacpp_handler_settings
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamaCppConfig

    settings = get_llamacpp_handler_settings()
    if not settings:
        return None
    try:
        return LlamaCppConfig(**settings)
    except (TypeError, ValueError) as exc:  # pydantic ValidationError is a ValueError
        logger.warning(f"llama.cpp handler config invalid; disabling handler: {exc}")
        return None


async def _init_local_llm_manager(
    app: Any,
    route_enabled: Callable[[str], bool],
    *,
    deferred: bool,
) -> None:
    try:
        if getattr(app.state, "llm_manager", None) is not None:
            return

        try:
            _llm_routes_enabled = route_enabled("llamacpp") or route_enabled("llm")
        except _STARTUP_GUARD_EXCEPTIONS:
            _llm_routes_enabled = True
        if not _llm_routes_enabled:
            logger.debug("Local LLM inference manager skipped (llm/llamacpp routes disabled)")
            return

        from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
        from tldw_Server_API.app.core.Local_LLM import LLMInferenceManager, LLMManagerConfig

        _llama_cfg = _llamacpp_handler_config()
        cfg_kwargs = {}
        if _llama_cfg:
            cfg_kwargs["llamacpp"] = _llama_cfg

        manager = await await_owned_worker(
            asyncio.to_thread(LLMInferenceManager, LLMManagerConfig(**cfg_kwargs)),
            on_cancel_result=lambda constructed: asyncio.to_thread(constructed.cleanup_on_exit),
        )
        app.state.llm_manager = manager
        on_startup_failure(_release_local_manager, app, manager)
        await _init_llamacpp_runtime_reconciler(app, manager, deferred=deferred)
        try:
            from tldw_Server_API.app.api.v1.endpoints import llamacpp as _llamacpp_module

            vars(_llamacpp_module)["llm_manager"] = manager
        except _STARTUP_GUARD_EXCEPTIONS as _llm_ep_err:
            logger.debug(f"LLM manager initialized but not injected into llama.cpp endpoints: {_llm_ep_err}")
        logger.info(
            ("Deferred startup: " if deferred else "App Startup: ")
            + "Local LLM inference manager initialized"
        )
    except _STARTUP_GUARD_EXCEPTIONS as _llm_init_err:
        if deferred:
            logger.debug(f"Deferred startup: local LLM manager skipped/failed: {_llm_init_err}")
        else:
            logger.warning(
                "Local LLM inference manager not initialized; llama.cpp endpoints will return 503: "
                f"{_llm_init_err}"
            )


async def _init_llamacpp_runtime_reconciler(app: Any, manager: Any, *, deferred: bool) -> None:
    supervisor = getattr(manager, "llamacpp_supervisor", None)
    if supervisor is None:
        return
    try:
        from tldw_Server_API.app.core.Local_LLM import llamacpp_runtime_reconciler as reconciler_module

        reconciler = reconciler_module.LlamaCppRuntimeReconciler(supervisor)
        app.state.llamacpp_runtime_reconciler = reconciler
        on_startup_failure(lambda: reconciler.shutdown())
        await reconciler.reconcile_startup()
        logger.info(
            ("Deferred startup: " if deferred else "App Startup: ")
            + "llama.cpp runtime reconciliation complete"
        )
    except Exception as exc:  # noqa: BLE001 - autostart reconciliation must not block API startup.
        logger.warning(
            ("Deferred startup: " if deferred else "App Startup: ")
            + f"llama.cpp runtime reconciliation skipped/failed: {exc}"
        )


async def _init_mcp_server(app: Any, *, deferred: bool) -> Any | None:
    try:
        from tldw_Server_API.app.core.MCP_unified import get_mcp_server

        mcp_server = get_mcp_server()
        if not getattr(mcp_server, "initialized", False):
            on_startup_failure(_release_mcp_server, mcp_server)
        if not deferred:
            logger.info("App Startup: Initializing MCP Unified server...")
        await mcp_server.initialize()
        logger.info(
            ("Deferred startup: " if deferred else "App Startup: ")
            + "MCP Unified server initialized successfully"
        )
        return mcp_server
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if deferred:
            logger.debug(f"Deferred startup: MCP Unified server skipped/failed: {exc}")
        else:
            logger.exception(f"App Startup: Failed to initialize MCP Unified server: {exc}")
            logger.warning("Ensure MCP_JWT_SECRET and MCP_API_KEY_SALT environment variables are set")
        return None


async def _release_mcp_server(server: Any) -> None:
    from tldw_Server_API.app.core.Utils.app_services import app_services

    try:
        await server.shutdown()
        await server.wait_for_shutdown_completion()
    finally:
        services = app_services()
        if services.mcp_server is server:
            services.mcp_server = None


async def _release_local_manager(app: Any, manager: Any) -> None:
    import sys

    llamacpp = sys.modules.get("tldw_Server_API.app.api.v1.endpoints.llamacpp")
    if llamacpp is not None and getattr(llamacpp, "llm_manager", None) is manager:
        vars(llamacpp)["llm_manager"] = None
    if getattr(app.state, "llm_manager", None) is manager:
        app.state.llm_manager = None
        app.state.llamacpp_runtime_reconciler = None
    await asyncio.to_thread(manager.cleanup_on_exit)


async def _init_provider_manager(*, deferred: bool) -> Any | None:
    try:
        from tldw_Server_API.app.core.Chat.provider_manager import (
            get_provider_manager,
            initialize_provider_manager,
            release_provider_manager,
        )
        from tldw_Server_API.app.core.LLM_Calls.adapter_registry import get_registry

        providers = get_registry().list_providers()
        previous = get_provider_manager()
        provider_manager = initialize_provider_manager(
            providers, primary_provider=providers[0] if providers else None
        )
        async with acquiring_startup_resource(release_provider_manager, provider_manager, previous):
            await provider_manager.start_health_checks()
        if deferred:
            logger.info(f"Deferred startup: Provider manager ready ({len(providers)} providers)")
        else:
            logger.info(f"App Startup: Provider manager initialized with {len(providers)} providers")
        return provider_manager
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if deferred:
            logger.debug(f"Deferred startup: provider manager skipped/failed: {exc}")
        else:
            logger.exception(f"App Startup: Failed to initialize provider manager: {exc}")
        return None


async def _init_request_queue(*, deferred: bool) -> Any | None:
    try:
        from tldw_Server_API.app.core.Chat.request_queue import (
            get_request_queue,
            initialize_request_queue,
            release_request_queue,
        )
        from tldw_Server_API.app.core.config import chat_queued_execution_enabled, load_comprehensive_config

        cfg = load_comprehensive_config()
        chat_cfg = {}
        if cfg and cfg.has_section("Chat-Module"):
            chat_cfg = dict(cfg.items("Chat-Module"))
        if chat_queued_execution_enabled(cfg):
            from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
                STREAM_DAEMON_POOL,
                SYNC_ADAPTER_CALL_POOL,
            )

            configured = int(chat_cfg.get("max_concurrent_requests", 10))
            pool_ceiling = max(1, min(SYNC_ADAPTER_CALL_POOL.capacity, STREAM_DAEMON_POOL.capacity))
            # Bound worker concurrency to active daemon pool capacity so bursts queue
            # instead of triggering immediate DaemonCapacityError 503 rejections.
            capacity = max(1, min(configured, pool_ceiling))
            if configured != capacity:
                logger.warning(
                    "Adjusted chat queue concurrency from {} to {} (daemon pool ceiling {}; "
                    "tune CHAT_SYNC_ADAPTER_MAX_WORKERS / CHAT_STREAM_DAEMON_MAX_WORKERS to raise)",
                    configured,
                    capacity,
                    pool_ceiling,
                )
            previous = get_request_queue()
            request_queue = initialize_request_queue(
                max_queue_size=int(chat_cfg.get("max_queue_size", 100)),
                max_concurrent=capacity,
                global_rate_limit=int(chat_cfg.get("rate_limit_per_minute", 60)),
                per_client_rate_limit=int(chat_cfg.get("rate_limit_per_conversation_per_minute", 20)),
            )
            async with acquiring_startup_resource(release_request_queue, request_queue, previous):
                await request_queue.start(num_workers=capacity)
            if deferred:
                logger.info("Deferred startup: Request queue online")
            else:
                logger.info("App Startup: Request queue initialized with {} workers", capacity)
            return request_queue
        if not deferred:
            logger.info("App Startup: Request queue disabled (QUEUED_EXECUTION is off)")
        return None
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if deferred:
            logger.debug(f"Deferred startup: request queue skipped/failed: {exc}")
        else:
            logger.exception(f"App Startup: Failed to initialize request queue: {exc}")
        return None


async def _init_rate_limiter(*, deferred: bool) -> None:
    try:
        from tldw_Server_API.app.core.config import rg_enabled as _rg_enabled_flag

        if _rg_enabled_flag(True):
            logger.info(
                ("Deferred startup: " if deferred else "App Startup: ")
                + "Rate limiter skipped (RG enabled)"
            )
            return
        from tldw_Server_API.app.core.Chat.rate_limiter import RateLimitConfig, initialize_rate_limiter
        from tldw_Server_API.app.core.config import load_comprehensive_config

        cfg = load_comprehensive_config()
        chat_cfg = {}
        if cfg and cfg.has_section("Chat-Module"):
            chat_cfg = dict(cfg.items("Chat-Module"))
        rl_cfg = RateLimitConfig(
            global_rpm=int(chat_cfg.get("rate_limit_per_minute", 60)),
            per_user_rpm=int(chat_cfg.get("rate_limit_per_user_per_minute", 20)),
            per_conversation_rpm=int(chat_cfg.get("rate_limit_per_conversation_per_minute", 10)),
            per_user_tokens_per_minute=int(chat_cfg.get("rate_limit_tokens_per_minute", 10000)),
        )
        initialize_rate_limiter(rl_cfg)
        logger.info(
            ("Deferred startup: " if deferred else "App Startup: ")
            + "Rate limiter "
            + ("online" if deferred else "initialized")
        )
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if deferred:
            logger.debug(f"Deferred startup: rate limiter skipped/failed: {exc}")
        else:
            logger.exception(f"App Startup: Failed to initialize rate limiter: {exc}")


async def _init_tts_service(*, deferred: bool) -> None:
    try:
        from tldw_Server_API.app.core.TTS import tts_service_v2, voice_manager

        previous = tts_service_v2._service_instance
        service = await tts_service_v2.get_tts_service_v2()
        if service is not previous:
            on_startup_failure(tts_service_v2.close_tts_service_v2)
        if await voice_manager.init_voice_manager():
            on_startup_failure(voice_manager.shutdown_voice_manager)
        logger.info(
            ("Deferred startup: " if deferred else "App Startup: ")
            + "TTS service "
            + ("ready" if deferred else "initialized successfully")
        )
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if deferred:
            logger.debug(f"Deferred startup: TTS skipped/failed: {exc}")
        else:
            logger.exception(f"App Startup: Failed to initialize TTS service: {exc}")
            logger.warning("TTS functionality will be unavailable")


async def _init_chunking_templates(*, deferred: bool) -> None:
    try:
        from tldw_Server_API.app.core.Chunking.template_initialization import ensure_templates_initialized

        ok = ensure_templates_initialized()
        if ok:
            logger.info(
                ("Deferred startup: " if deferred else "App Startup: ")
                + "Chunking templates "
                + ("ready" if deferred else "initialized successfully")
            )
        else:
            if deferred:
                logger.debug("Deferred startup: Chunking templates incomplete")
            else:
                logger.warning("App Startup: Chunking templates initialization incomplete")
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if deferred:
            logger.debug(f"Deferred startup: chunking templates skipped/failed: {exc}")
        else:
            logger.exception(f"App Startup: Failed to initialize chunking templates: {exc}")


async def _init_embeddings_dim_check(*, deferred: bool) -> None:
    try:
        enabled = os.getenv("EMBEDDINGS_STARTUP_DIM_CHECK_ENABLED", "false").lower() in {
            "true",
            "1",
            "yes",
            "y",
            "on",
        }
        if not enabled:
            return
        strict_mode = os.getenv("EMBEDDINGS_DIM_CHECK_STRICT", "false").lower() in {
            "true",
            "1",
            "yes",
            "y",
            "on",
        }
        if not deferred:
            logger.info("App Startup: Running embeddings dimension sanity check (opt-in)")

        from chromadb.errors import ChromaError

        from tldw_Server_API.app.core.config import settings as _emb_settings
        from tldw_Server_API.app.core.Embeddings.chroma_results import embedding_rows
        from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

        read_errors = (*_STARTUP_GUARD_EXCEPTIONS, ChromaError)
        failures: list[str] = []

        def _check_user(user_id: str) -> None:
            mgr = ChromaDBManager(user_id=user_id, user_embedding_config=_emb_settings)
            try:
                for col in mgr.client.list_collections():
                    name = getattr(col, "name", None) or (col.get("name") if isinstance(col, dict) else col)
                    try:
                        collection = mgr.client.get_collection(name=name)
                        expected = (collection.metadata or {}).get("embedding_dimension")
                        if expected is None:
                            continue
                        expected = int(expected)
                        sample = collection.get(limit=1, include=["embeddings"])
                        rows = embedding_rows(sample)
                        if len(rows) == 0:
                            ids = sample.get("ids")
                            if (ids is None and sample.get("embeddings") is None) or (ids is not None and len(ids)):
                                raise ValueError("missing requested embedding")
                            continue
                        actual = len(rows[0])
                        if actual != expected:
                            failures.append(
                                f"Embeddings dimension mismatch (user={user_id}) in collection "
                                f"'{name}': expected={expected}, actual={actual}"
                            )
                    except read_errors as exc:
                        failures.append(
                            f"Cannot check embedding dimension (user={user_id}) in collection '{name}': {type(exc).__name__}"
                        )
            finally:
                mgr.close()

        auth_mode = str(_emb_settings.get("AUTH_MODE") or load_auth_config().mode)
        user_ids: Iterable[str]
        if auth_mode == "multi_user":
            base = _emb_settings.get("USER_DB_BASE_DIR")
            if not base or not Path(base).is_dir():
                logger.warning("Embeddings dimension check: USER_DB_BASE_DIR missing or does not exist in multi_user mode")
                return
            user_ids = (entry.name for entry in Path(base).iterdir() if entry.is_dir())
        else:
            user_ids = (str(_emb_settings.get("SINGLE_USER_FIXED_ID", "1")),)

        for user_id in user_ids:
            try:
                _check_user(user_id)
            except read_errors as exc:
                failures.append(f"Cannot check embedding dimensions (user={user_id}): {type(exc).__name__}")

        if failures:
            for failure in failures:
                logger.error(("Deferred startup: " if deferred else "") + failure)
            if strict_mode:
                raise RuntimeError("EMBEDDINGS_STARTUP_DIM_CHECK_FAILED")
        else:
            logger.info("Embeddings dimension check OK" if deferred else "Embeddings dimension sanity check: OK (no mismatches)")
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        if isinstance(exc, RuntimeError) and str(exc) == "EMBEDDINGS_STARTUP_DIM_CHECK_FAILED":
            raise
        if deferred:
            logger.debug(f"Deferred startup: embeddings dimension check skipped/failed: {exc}")
        else:
            logger.exception(f"Embeddings dimension sanity check failed: {exc}")
