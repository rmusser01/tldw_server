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
    try:
        await shutdown_owned_ocr()
    except guard_exceptions as exc:
        logger.warning("Managed OCR cleanup failed ({})", type(exc).__name__)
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


async def shutdown_owned_ocr() -> None:
    """Reap local OCR children after all consumers stop and before executor shutdown."""
    from anyio.to_thread import run_sync

    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.managed_processes import shutdown_managed_processes

    # The default asyncio executor may itself be occupied by OCR requests.
    try:
        async with asyncio.timeout(6.0):
            # From AnyIO 4.17 a cancelled call waits for its thread unless told to abandon it.
            await run_sync(shutdown_managed_processes, abandon_on_cancel=True)
    except TimeoutError:
        logger.warning("Timed out waiting for managed OCR shutdown")
