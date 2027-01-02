"""Run one opted-in workspace indexing reservation without retrying paid work."""

from __future__ import annotations

import asyncio
from contextvars import Context
from typing import Any

from loguru import logger

from ..DB_Management.media_vector_publication import PublicationOutcome
from ..DB_Management.scope_context import scoped_context
from ..Jobs.manager import JobManager
from ..Jobs.operations.vector_execution import read_vector_execution
from ..Jobs.resource_contracts import ResourceAttempt
from ..Usage.llm_call_context import llm_call_context
from ..workspace_vector_contract import DOMAIN, RESOURCE, matches_deployment
from .vector_limits import call_seconds, execution_seconds, plan_batches
from .vector_policy import load_vector_snapshot, validate_vector_attempt, vector_deployment_id
from .vector_provider import VectorRequestRefused, embed_approved_batch
from .vector_publication import (
    prepare_publication,
    publish_vectors,
    recover_publication,
)


class _LostAttempt(Exception):
    """This delivery has no authority to change the Job."""


async def _settle(
    manager: JobManager, attempt: ResourceAttempt, payload: dict[str, Any], outcome: PublicationOutcome | None = None,
) -> PublicationOutcome | None:
    """Only durable Media evidence can close a post-cutoff Job."""
    if outcome is None:
        outcome = await asyncio.to_thread(recover_publication, attempt, payload)
    if outcome.generation != payload["media_generation"] or (outcome.committed and outcome.chunks <= 0):
        raise ValueError("vector_receipt_mismatch")
    if not await asyncio.to_thread(manager.settle_vector_attempt, attempt, published=outcome.committed):
        return None
    return outcome


async def _run(
    manager: JobManager, attempt: ResourceAttempt, reconciliation: bool, sent: set[int],
) -> PublicationOutcome | None:
    """Record in sent each batch that may have been charged, however the run ends."""
    start = asyncio.get_running_loop().time()
    reservation = await asyncio.to_thread(
        read_vector_execution, manager, attempt, phase="reconciling" if reconciliation else "reserved",
    )
    if reservation is None:
        return None
    payload, elapsed = reservation
    active = await asyncio.to_thread(vector_deployment_id)
    if not matches_deployment(payload["deployment_id"], active, reconciliation=reconciliation):
        if reconciliation:
            return None
        raise ValueError("vector_deployment_changed")
    if reconciliation:
        return await _settle(manager, attempt, payload)

    deadline = start + execution_seconds() - elapsed
    if deadline <= asyncio.get_running_loop().time():
        raise TimeoutError
    async with asyncio.timeout_at(deadline):
        snapshot = await load_vector_snapshot(payload)
        route = await validate_vector_attempt(attempt, snapshot, payload=payload)
        batches = plan_batches(snapshot, route)
        await asyncio.to_thread(prepare_publication, attempt, payload, snapshot, route.space)

        dispatched = False

        async def checkpoint(*, sending: bool = False) -> None:
            """The runtime may wait for quota; check again after the wait."""
            nonlocal dispatched
            current = await validate_vector_attempt(attempt, snapshot, payload=payload, prepared=True)
            if current.revision != route.revision or current.space != route.space:
                raise ValueError("vector_route_changed")
            if sending and not dispatched:
                if not await asyncio.to_thread(manager.mark_vector_dispatched, attempt):
                    raise _LostAttempt
                dispatched = True
            live = await asyncio.to_thread(
                read_vector_execution, manager, attempt, phase="dispatched" if dispatched else "reserved",
            )
            if live is None or live[0] != payload:
                raise _LostAttempt
            if live[1] >= execution_seconds() or asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError

        async def before_send() -> None:
            await checkpoint(sending=True)
            sent.add(len(vectors))

        vectors: list[list[float]] = []
        for batch in batches:
            await checkpoint()
            try:
                async with asyncio.timeout(call_seconds(route.timeout_seconds)) as timer:
                    result = await embed_approved_batch(route, batch, before_send=before_send)
                if timer.expired() or len(result) != len(batch):
                    raise ValueError("vector_batch_invalid")
                vectors.extend(route.space.query_vector(values) for values in result)
            except VectorRequestRefused:
                sent.discard(len(vectors))
                raise

        await checkpoint()
        if not await asyncio.to_thread(manager.begin_vector_publication, attempt):
            return None

    # Never interrupt a native commit or infer failure from a lost response.
    # A lost lease leaves the exact publication for proof-only recovery.
    try:
        outcome = await asyncio.to_thread(publish_vectors, attempt, payload, snapshot, route.space, vectors)
    except (OSError, RuntimeError, ValueError):
        logger.warning("Workspace vector publication requires journal verification")
        outcome = None
    return await _settle(manager, attempt, payload, outcome)


async def _run_as_owner(
    manager: JobManager, attempt: ResourceAttempt, reconciliation: bool,
) -> PublicationOutcome | None:
    scope = attempt.binding.scope
    if scope.domain != DOMAIN or scope.resource != RESOURCE:
        return None
    owner = scope.owner_user_id
    with (
        manager.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id=owner),
        scoped_context(user_id=int(owner), is_admin=False),
        llm_call_context(user_id=int(owner), operation="embeddings", endpoint="workspace_vector"),
    ):
        sent: set[int] = set()
        try:
            return await _run(manager, attempt, reconciliation, sent)
        except _LostAttempt:
            return None
        except PermissionError:
            reason = "workspace_vector_permission_denied"
        except TimeoutError:
            reason = "workspace_vector_deadline"
        except LookupError:
            reason = "workspace_vector_source_unavailable"
        except (OSError, RuntimeError, ValueError, TypeError):
            reason = "workspace_vector_attempt_failed"
        if sent:
            # Whatever stopped the run, the owner may still be billed for what was sent.
            reason = "workspace_vector_dispatch_uncertain"

        # The exact lease guard refuses generic failure beyond the publication
        # cutoff. Other backend exceptions propagate to lease recovery.
        if not reconciliation:
            await asyncio.to_thread(
                manager.fail_job, attempt.job_id, error=reason, error_code=reason,
                retryable=False, quarantine=False, require_live_lease=True,
                expected_uuid=attempt.job_uuid, worker_id=attempt.worker_id, lease_id=attempt.lease_id,
            )
        logger.warning("Workspace vector execution interrupted: {}", reason)
        return None


async def execute_vector_attempt(
    attempt: ResourceAttempt, *, manager: JobManager, reconciliation: bool = False,
) -> PublicationOutcome | None:
    """Start with fresh accounting, credential and authorization context, even when embedded."""
    return await asyncio.create_task(_run_as_owner(manager, attempt, reconciliation), context=Context())
