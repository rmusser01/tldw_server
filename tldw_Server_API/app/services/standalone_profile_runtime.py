"""One explicit standalone owner; polling code only borrows published readiness."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from tldw_Server_API.app.core.AuthNZ.database import (
    _capture_db_pool_ownership,
    _close_owned_db_pool,
)
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.UserProfiles.pipeline.composition import (
    ProfileCompositionNotReady,
    ProfilePipelineComposition,
    initialize_profile_pipeline,
    invalidate_profile_pipeline,
    require_initialized_profile_pipeline,
)
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services.startup_auth import AuthStartupError, init_auth_services


@asynccontextmanager
async def standalone_profile_runtime() -> AsyncIterator[ProfilePipelineComposition]:
    """Own cold startup and live-loop finalization, or passively borrow readiness."""
    services = app_services()
    if services.db_pool is not None:
        yield require_initialized_profile_pipeline(services.db_pool)
        return

    with overrides._capture_provider_task_ownership() as providers, _capture_db_pool_ownership(services) as database:
        primary_cancellation: asyncio.CancelledError | None = None
        try:
            pool = await init_auth_services()
            providers.require_current()
            database.require_current()
            if pool is not services.db_pool or not any(pool is owned for owned in database.pools):
                raise ProfileCompositionNotReady()
            try:
                root = await initialize_profile_pipeline(pool)
            except ProfileCompositionNotReady:
                raise AuthStartupError("PROFILE_PIPELINE_STARTUP_FAILED") from None
            providers.require_current()
            yield root
        except asyncio.CancelledError as exc:
            primary_cancellation = exc
            raise
        finally:
            database.closing = True

            async def finalize() -> None:
                # The caller has already quiesced its poller before leaving the
                # context. A failed provider drain retains its pool dependency.
                await overrides._drain_owned_provider_tasks(providers)
                for owned in reversed(database.pools):
                    invalidate_profile_pipeline(owned)
                    await _close_owned_db_pool(owned, timeout=overrides._OVERRIDE_REFRESH_TIMEOUT_SECONDS)
                    if services.db_pool is owned:
                        services.db_pool = None

            cleanup = asyncio.create_task(finalize())
            cancellation = primary_cancellation
            while not cleanup.done():
                try:
                    await asyncio.wait((cleanup,))
                except asyncio.CancelledError as exc:
                    cancellation = exc
            # Consume failures before propagating cancellation; never discard
            # failed cleanup or leave a hidden finalizer on a stopped loop.
            try:
                cleanup.result()
            except Exception as exc:
                if cancellation is not None:
                    raise cancellation from exc
                raise
            if cancellation is not None:
                raise cancellation
