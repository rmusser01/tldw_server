"""
Post-worker non-worker cleanup helper extracted from the application lifespan.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from loguru import logger


@dataclass
class PostWorkerNonWorkerCleanupHandles:
    """Updated handles produced by post-worker non-worker cleanup."""


async def run_shutdown_post_worker_non_worker_cleanup(
    *,
    guard_exceptions: tuple[type[BaseException], ...],
    personalization_lifecycle_owned: bool = False,
) -> PostWorkerNonWorkerCleanupHandles:
    """Run post-worker cleanup that is not owned by lifecycle worker handles."""
    if not personalization_lifecycle_owned:
        try:
            await _shutdown_personalization_consolidation(
                guard_exceptions=guard_exceptions,
            )
        except guard_exceptions as exc:
            logger.bind(error_type=type(exc).__name__).debug(
                "Post-worker personalization cleanup skipped after guarded exception"
            )
    try:
        _close_cached_optional_workflows_db()
    except guard_exceptions as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "Post-worker optional Workflows DB cleanup skipped after guarded exception"
        )
    try:
        await _shutdown_llm_provider_override_recovery()
    except guard_exceptions as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "Post-worker provider override recovery cleanup skipped after guarded exception"
        )
    try:
        from tldw_Server_API.app.core.Monitoring.notification_service import (
            shutdown_notification_service,
        )

        await asyncio.to_thread(shutdown_notification_service)
    except guard_exceptions as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "Post-worker monitoring notification cleanup skipped after guarded exception"
        )
    return PostWorkerNonWorkerCleanupHandles()


async def _shutdown_personalization_consolidation(**kwargs):
    from tldw_Server_API.app.services.shutdown_personalization_consolidation import (
        shutdown_personalization_consolidation,
    )

    await shutdown_personalization_consolidation(**kwargs)


def _close_cached_optional_workflows_db() -> None:
    from tldw_Server_API.app.api.v1.API_Deps.Workflows_DB_Deps import (
        close_cached_workflows_db_for_user,
    )

    close_cached_workflows_db_for_user()


async def _shutdown_llm_provider_override_recovery() -> None:
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        shutdown_llm_provider_override_recovery,
    )

    await shutdown_llm_provider_override_recovery()
