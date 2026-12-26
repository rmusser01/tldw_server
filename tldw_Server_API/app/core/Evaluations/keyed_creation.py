"""Coordinate keyed API creates with mandatory audit and the core in-process runner."""

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

import anyio

from tldw_Server_API.app.core.DB_Management.evaluation_creation import Creation, EvaluationCreateRepository
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as service_module

from .run_recovery import dispatch_run, execution_request


async def create_resource(
    service: service_module.UnifiedEvaluationService,
    entity: str,
    key: str,
    owner: str,
    data: dict[str, Any],
    *,
    admit_run: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
    webhook_user_id: str | None = None,
) -> Creation:
    """Return a committed creation or a compatible replay without repeating its side effects."""
    if entity == "evaluation":
        data["eval_type"], data["eval_spec"] = service.normalize_definition(data["eval_type"], data["eval_spec"])
        data["dataset"] = None if data["dataset_id"] else (data["dataset"] or None)
    if entity != "run":
        data["metadata"] = data["metadata"] or {}
    repo = EvaluationCreateRepository(service.db, owner, entity, key, data)
    prior = await anyio.to_thread.run_sync(repo.read) if entity == "run" else None
    if prior and not prior.dispatch_pending:
        return prior

    evaluation = None
    if entity == "run":
        evaluation = await anyio.to_thread.run_sync(
            partial(service.db.get_evaluation, data["eval_id"], created_by=owner)
        )
        if evaluation is None:
            raise ValueError(f"Evaluation {data['eval_id']} not found")
        if admit_run is None:
            raise ValueError("Run admission is required")
        credentials = await admit_run(evaluation)
        repo.dispatch_request = execution_request(data["dataset_override"], webhook_user_id, credentials, data["config"])

    async def audit(entity_id):
        if entity == "run":
            await service_module.log_run_started_async(
                user_id=owner, run_id=entity_id, eval_id=data["eval_id"], target_model=data["target_model"]
            )
        elif entity == "dataset":
            await service_module.log_dataset_created_async(
                user_id=owner, dataset_id=entity_id, name=data["name"], samples=len(data["samples"])
            )
        else:
            await service_module.log_evaluation_created_async(
                user_id=owner, eval_id=entity_id, name=data["name"], eval_type=data["eval_type"]
            )

    def audit_from_worker(entity_id: str) -> None:
        anyio.from_thread.run(audit, entity_id)

    creation = prior if prior is not None else await anyio.to_thread.run_sync(repo.publish, audit_from_worker)
    if creation.dispatch_pending:
        if evaluation is None:
            raise ValueError("Run dispatch requires an evaluation")
        run_id = creation.row["id"]

        async def execute():
            await dispatch_run(service, run_id, credentials, data["config"] or {})

        await _handoff(repo, run_id, execute)
    return creation


async def _handoff(repo: EvaluationCreateRepository, run_id: str, execute: Callable[[], Awaitable[None]]) -> None:
    """Schedule only the claimant's task; allow execution only after its acknowledgement commits."""
    committed = asyncio.get_running_loop().create_future()

    async def after_commit():
        if await committed:
            await execute()

    def schedule():
        coroutine = after_commit()
        try:
            asyncio.create_task(coroutine)
        except BaseException:
            coroutine.close()
            raise

    def dispatch():
        try:
            repo.handoff(run_id, partial(anyio.from_thread.run_sync, schedule))
        except BaseException:
            anyio.from_thread.run_sync(committed.set_result, False)
            raise
        anyio.from_thread.run_sync(committed.set_result, True)

    await anyio.to_thread.run_sync(dispatch)
