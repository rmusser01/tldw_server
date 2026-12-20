"""
Reading import Jobs worker.

Consumes core Jobs entries for reading list imports and delegates to
`handle_reading_import_job`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.Collections.reading_import_jobs import (
    READING_IMPORT_DOMAIN,
    READING_IMPORT_JOB_TYPE,
    cleanup_settled_reading_import,
    handle_reading_import_job,
    reading_import_queue,
    reclaim_settled_reading_imports,
    staged_reading_imports,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK


async def run_reading_import_jobs_worker() -> None:
    worker_id = (os.getenv("READING_IMPORT_JOBS_WORKER_ID") or f"reading-import-{os.getpid()}").strip()
    queue = reading_import_queue()
    cfg = WorkerConfig(
        domain=READING_IMPORT_DOMAIN,
        queue=queue,
        worker_id=worker_id,
    )
    jm = JobManager()
    sdk = WorkerSDK(jm, cfg)
    logger.info(f"Reading import worker starting: queue={queue} worker_id={worker_id}")
    staged: Iterator[Path] | None = None
    more = False

    async def reconcile_once() -> None:
        nonlocal more, staged
        try:
            if not more or staged is None:
                staged = staged_reading_imports()
            more = await asyncio.to_thread(reclaim_settled_reading_imports, jm, staged)
        except Exception as exc:  # noqa: BLE001 -- isolate reconciliation faults so the import worker keeps processing jobs
            more = False
            staged = None
            logger.bind(error_type=type(exc).__name__).warning("Reading import reconciliation pass failed")

    await reconcile_once()

    async def reconcile() -> None:
        while True:
            await asyncio.sleep(1 if more else 300)
            await reconcile_once()

    recovery = asyncio.create_task(reconcile())
    try:
        await sdk.run(
            handler=handle_reading_import_job, job_type=READING_IMPORT_JOB_TYPE,
            on_completed=cleanup_settled_reading_import, on_failed=cleanup_settled_reading_import,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(f"Reading import worker crashed: queue={queue} worker_id={worker_id}")
        raise
    finally:
        recovery.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await recovery


async def main() -> None:
    """Load the provider-override store, then take jobs: LLM claims calls refuse until it is loaded (TASK-15581)."""
    from tldw_Server_API.app.core.Moderation.gateway_hooks import register_moderation_gateway_hooks
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides

    await asyncio.to_thread(register_moderation_gateway_hooks, worker=True)
    async with standalone_llm_provider_overrides():
        await run_reading_import_jobs_worker()


if __name__ == "__main__":
    asyncio.run(main())
