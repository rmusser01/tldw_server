"""Reserved, serial workspace vector consumer owned by the normal ingest worker."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core import workspace_vector_contract as vector
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.poller_claims import current_poller_claims
from tldw_Server_API.app.core.Jobs.resource_contracts import ResourceAttempt, ResourceBinding, ResourceScope
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK, exception_types

_HEARTBEAT_SECONDS = 15
_POLL_SECONDS = 2
_RETRY_SECONDS = 5
_MAX_RETRY_SECONDS = 300


@dataclass(frozen=True)
class VectorRoute:
    """Identity shared by presence, claims and the final dispatch guard."""

    queue: str
    worker_id: str
    deployment_id: str
    lease_seconds: int


async def _renew(manager: JobManager, attempt: ResourceAttempt, seconds: int) -> float:
    """Never extend an expired or reassigned lease, even with relaxed Jobs defaults."""
    deadline = await asyncio.to_thread(
        manager.renew_owned_job_lease, attempt.job_id, seconds=seconds,
        worker_id=attempt.worker_id, lease_id=attempt.lease_id,
    )
    if deadline is None or deadline <= time.monotonic():
        raise WorkerLeaseLost("Vector attempt lease lost")
    return deadline


async def _keep_lease(manager: JobManager, attempt: ResourceAttempt, seconds: int, deadline: float) -> None:
    """Renew halfway through the actual (possibly capped) database lease."""
    while True:
        await asyncio.sleep(max(0, deadline - time.monotonic()) / 2)
        deadline = await _renew(manager, attempt, seconds)


async def dispatch(
    job: dict[str, Any], manager: JobManager, route: VectorRoute, *, reconciliation: bool,
) -> None:
    """Run only the exact acquired attempt. Execution alone may settle it."""
    from tldw_Server_API.app.core.Workspaces.vector_execution import execute_vector_attempt

    payload = vector.validate_vector_payload(job["payload"])
    if (
        route.queue != vector.resolve_vector_queue()
        or job["domain"] != vector.DOMAIN
        or job["job_type"] != vector.JOB_TYPE
        or job["resource"] != vector.RESOURCE
        or job["queue"] != route.queue
        or job["worker_id"] != route.worker_id
        or not vector.matches_deployment(payload["deployment_id"], route.deployment_id, reconciliation=reconciliation)
        or payload["owner_user_id"] != job["owner_user_id"]
        or job.get("vector_phase", "reserved") != ("reconciling" if reconciliation else "reserved")
    ):
        raise ValueError("Invalid vector delivery")
    attempt = ResourceAttempt(
        job["id"], job["uuid"], route.worker_id, job["lease_id"],
        ResourceBinding(
            ResourceScope(vector.DOMAIN, job["owner_user_id"], vector.RESOURCE),
            job["resource_authority_uuid"], job["resource_generation"],
        ),
    )
    if not await asyncio.to_thread(manager.validate_resource_attempt, attempt):
        raise WorkerLeaseLost("Invalid vector authority")
    deadline = await _renew(manager, attempt, route.lease_seconds)
    async with asyncio.TaskGroup() as group:
        renewal = group.create_task(_keep_lease(manager, attempt, route.lease_seconds, deadline))
        try:
            await execute_vector_attempt(attempt, manager=manager, reconciliation=reconciliation)
        finally:
            renewal.cancel()


async def _wait(stop: asyncio.Event, seconds: float) -> None:
    """Wake idle polling and heartbeats immediately on drain."""
    try:
        await asyncio.wait_for(stop.wait(), seconds)
    except TimeoutError:
        return


Handler = Callable[[dict[str, Any], VectorRoute, bool], Awaitable[None]]


async def _consume(sdk: WorkerSDK, route: VectorRoute, stop: asyncio.Event, handler: Handler) -> None:
    """Alternate exact claims; the SDK dispatches one at a time."""
    last_was_recovery = False

    async def claim() -> dict[str, Any] | None:
        nonlocal last_was_recovery
        for reconciliation in (not last_was_recovery, last_was_recovery):
            if stop.is_set() or JobManager._ACQUIRE_GATE_ENABLED:
                sdk.stop()
                return None
            acquire = sdk.jm.acquire_vector_reconciliation if reconciliation else sdk.jm.acquire_vector_job
            with JobManager.scoped_rls_context(is_admin=True, domain_allowlist=vector.DOMAIN, owner_user_id=None):
                job: dict[str, Any] | None = await asyncio.to_thread(
                    acquire, worker_id=route.worker_id, queue=route.queue,
                    deployment_id=route.deployment_id, lease_seconds=route.lease_seconds,
                )
            if job is not None:
                last_was_recovery = reconciliation
                return job
        return None

    async def deliver(job: dict[str, Any]) -> None:
        # Trust the claim path, not a phase asserted by the delivered row.
        poller = current_poller_claims.get()
        cancelled = False
        try:
            await handler(job, route, last_was_recovery)
        except asyncio.CancelledError:
            cancelled = True  # A thread may still be writing. Shutdown waits as long as the lease lasts.
            raise
        finally:
            # An abandoned lease can outlive its attempt. Shutdown must not wait for it.
            if poller is not None and not cancelled:
                poller.forget(route.worker_id)

    await sdk.run(handler=deliver, managed_claim=claim)


async def _heartbeat(manager: JobManager, route: VectorRoute) -> None:
    """Order even an interrupted registration before the final withdrawal."""
    with JobManager.scoped_rls_context(is_admin=True, domain_allowlist=vector.DOMAIN, owner_user_id=None):
        registration = asyncio.create_task(asyncio.to_thread(
            manager.register_vector_worker, worker_id=route.worker_id,
            queue=route.queue, deployment_id=route.deployment_id,
        ))
        try:
            await asyncio.shield(registration)
        except asyncio.CancelledError:
            # A cancelled to_thread call can otherwise resurrect withdrawn presence.
            await registration
            raise


async def _serve(
    manager: JobManager, stop: asyncio.Event, handler: Handler, *, queue: str, deployment: str, lease_seconds: int,
) -> None:
    """Consume under one deployment. Raises when that deployment can no longer be confirmed."""
    from tldw_Server_API.app.core.Workspaces.vector_policy import vector_deployment_id

    route = VectorRoute(queue, uuid4().hex, deployment, max(1, lease_seconds))
    sdk = WorkerSDK(manager, WorkerConfig(
        domain=vector.DOMAIN, queue=route.queue, worker_id=route.worker_id,
        lease_seconds=route.lease_seconds, retry_on_exception=False,
        backoff_base_seconds=_POLL_SECONDS, backoff_max_seconds=_POLL_SECONDS,
    ))
    async with asyncio.TaskGroup() as group:
        stopping = group.create_task(stop.wait())
        try:
            await _heartbeat(manager, route)
            consumer = group.create_task(_consume(sdk, route, stop, handler))
            while True:
                ended, _ = await asyncio.wait(
                    {consumer, stopping}, timeout=_HEARTBEAT_SECONDS, return_when=asyncio.FIRST_COMPLETED,
                )
                # A closed acquire gate ends the consumer once its current attempt is over.
                # Until then that attempt needs this presence, and shutdown waits for it.
                if ended:
                    break
                # Never keep advertising a stale override snapshot or changed storage.
                if await asyncio.to_thread(vector_deployment_id) != deployment:
                    raise RuntimeError("Vector deployment changed")
                if not stop.is_set():
                    await _heartbeat(manager, route)
        finally:
            stopping.cancel()
            sdk.stop()
            with JobManager.scoped_rls_context(is_admin=True, domain_allowlist=vector.DOMAIN, owner_user_id=None):
                await asyncio.to_thread(manager.withdraw_vector_worker, worker_id=route.worker_id, queue=route.queue)


async def run(
    manager: JobManager, stop: asyncio.Event, handler: Handler, *, override: str | None, lease_seconds: int,
) -> None:
    """Advertise only after preflight; isolate vector failures from ordinary ingestion.

    An unhealthy deployment withdraws the consumer. It returns with a new identity,
    under whatever deployment is current, once a later check succeeds.
    """
    try:
        queue = vector.resolve_vector_queue(override)
    except ValueError:
        logger.warning("Workspace vector queue is not routed to this worker; continuing media ingest")
        return
    delay = _RETRY_SECONDS
    while not stop.is_set() and not JobManager._ACQUIRE_GATE_ENABLED:
        try:
            from tldw_Server_API.app.core.Workspaces.vector_execution import execute_vector_attempt
            from tldw_Server_API.app.core.Workspaces.vector_policy import vector_deployment_id

            if not callable(execute_vector_attempt):
                raise RuntimeError("Missing vector execution")
            deployment = await asyncio.to_thread(vector_deployment_id)
            if stop.is_set() or JobManager._ACQUIRE_GATE_ENABLED:
                return
            delay = _RETRY_SECONDS
            await _serve(manager, stop, handler, queue=queue, deployment=deployment, lease_seconds=lease_seconds)
        except Exception as exc:  # noqa: BLE001 - optional consumer startup and drain isolation
            logger.warning(
                "Workspace vector consumer unavailable ({}); continuing media ingest", exception_types(exc)
            )
        if JobManager._ACQUIRE_GATE_ENABLED:
            return
        await _wait(stop, delay)
        delay = min(delay * 2, _MAX_RETRY_SECONDS)
