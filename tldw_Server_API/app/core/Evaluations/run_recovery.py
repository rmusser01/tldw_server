"""Resume the API's core Evaluations runner without serializing runtime credentials."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.evaluation_dispatch import (
    LEASE_SECONDS,
    RunDispatch,
    active_claim,
    pending_sqlite_files,
)
from tldw_Server_API.app.core.Evaluations.run_state import ACTIVE_RUN_STATUSES
from tldw_Server_API.app.core.Evaluations.webhook_identity import webhook_user_id_from_value
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context, mark_llm_quota_prechecked
from tldw_Server_API.app.core.Usage.llm_roots import llm_call_root

if TYPE_CHECKING:
    from .unified_evaluation_service import UnifiedEvaluationService


def execution_request(
    override: Any, webhook_user_id: str | None, credentials: Any, config: dict[str, Any] | None
) -> dict[str, Any]:
    """Reference the original admission without copying its key or the provider configuration."""
    return {
        "dataset_override": override.model_dump() if hasattr(override, "model_dump") else override,
        "webhook_user_id": webhook_user_id,
        "own_key": credentials is not None,
        "prechecked": current_llm_call_context().prechecked,
        "request_key": bool((config or {}).get("api_key")),
    }


async def _heartbeat(repo: RunDispatch, run_id: str, token: str, task: asyncio.Task[Any]) -> None:
    """Stop a stale worker even if its next progress write is far away."""
    while True:
        await asyncio.sleep(LEASE_SECONDS / 3)
        try:
            if await asyncio.to_thread(repo.renew, run_id, token):
                continue
        except Exception:  # noqa: BLE001 - losing durable ownership must stop this attempt
            logger.warning("Could not renew evaluation attempt {}", run_id)
        task.cancel()
        return


async def _notify_outcome(
    service: UnifiedEvaluationService, repo: RunDispatch, claim: dict[str, Any], run: dict[str, Any]
) -> None:
    """Retain the runner callback and the user's subscribed terminal event."""
    url = claim["webhook_url"]
    if not url:
        return
    status = run["status"]
    run_id, eval_id = run["id"], run["eval_id"]
    args = (run_id, claim["token"])
    if status != "cancelled" and repo.mark(*args, "delivered"):
        summary = run["results"] if status == "completed" else {"error": run["error_message"]}
        await service.runner._send_webhook(url, run_id, eval_id, status, summary)
    if service.enable_webhooks and service.webhook_manager and repo.mark(*args, "notified"):
        owner = claim["owner"]
        user = webhook_user_id_from_value(claim["request"]["webhook_user_id"]) or webhook_user_id_from_value(owner)
        event, data = {
            "completed": (
                WebhookEvent.EVALUATION_COMPLETED,
                {"run_id": run_id, "status": status, "results": run["results"]},
            ),
            "failed": (WebhookEvent.EVALUATION_FAILED, {"error": run["error_message"]}),
            "cancelled": (WebhookEvent.EVALUATION_CANCELLED, {"run_id": run_id}),
        }[status]
        await service.webhook_manager.send_webhook(user_id=user or owner, event=event, evaluation_id=run_id, data=data)


async def _execute(
    service: UnifiedEvaluationService,
    repo: RunDispatch,
    claim: dict[str, Any],
    credentials: Any,
    request_config: dict[str, Any] | None,
) -> None:
    from tldw_Server_API.app.core.Evaluations.eval_runner import run_llm_provider
    from tldw_Server_API.app.core.Usage.own_key_credentials import users_own_key_credentials

    run = claim["run"]
    run_id, eval_id = run["id"], run["eval_id"]
    owner, request = claim["owner"], claim["request"]
    evaluation = service.db.get_evaluation(eval_id, created_by=owner)
    if not evaluation:
        service.db.update_run_status(run_id, "failed", error_message="Evaluation unavailable")
        return
    config = request_config if request_config is not None else run["config"]
    if not claim["started"]:
        if not repo.mark(run_id, claim["token"], "started"):
            return
        try:
            await service.notify_run_started(
                run_id,
                eval_id,
                evaluation,
                run["target_model"],
                claim["webhook_url"],
                request["webhook_user_id"],
                owner,
            )
        except Exception:  # noqa: BLE001 - a failed start notification must not abandon an admitted run
            logger.warning("Failed to send evaluation start notification for {}", run_id)
    if request["own_key"] and credentials is None:
        provider, model = run_llm_provider(evaluation, config)
        credentials = await users_own_key_credentials(owner, provider, model=model)
        if credentials is None:
            service.db.update_run_status(run_id, "failed", error_message="Evaluation credential unavailable")
            return
    if request["request_key"] and not config.get("api_key"):
        service.db.update_run_status(
            run_id, "failed", error_message="Request-only credential unavailable after restart"
        )
        return
    await service._run_evaluation_async(
        run_id=run_id,
        eval_id=eval_id,
        created_by=owner,
        webhook_user_id=request["webhook_user_id"],
        eval_config={
            "eval_type": evaluation["eval_type"],
            "eval_spec": evaluation["eval_spec"],
            "dataset_id": evaluation.get("dataset_id"),
            "dataset_override": request["dataset_override"],
            "target_model": run["target_model"],
            "config": config,
            "created_by": owner,
            "provider_credentials": credentials,
            "_dispatch": repo,
            "_items": repo.items(run_id),
            "_run_id": run_id,
            "_progress": run["progress"],
        },
    )


async def dispatch_run(
    service: UnifiedEvaluationService,
    run_id: str,
    credentials: Any = None,
    request_config: dict[str, Any] | None = None,
) -> bool:
    """A fast handoff and a restarted API compete for the same expiring lease."""
    repo = RunDispatch(service.db)
    claim = repo.claim(run_id, initial=request_config is not None)
    if claim is None:
        return False
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("Evaluation execution requires a task")
    token = claim["token"]
    scope = active_claim.set((run_id, token))
    heartbeat = asyncio.create_task(_heartbeat(repo, run_id, token, task))
    finished = False
    try:
        if claim["run"]["status"] in ACTIVE_RUN_STATUSES:
            try:
                if request_config is None:
                    with llm_call_root(claim["owner"], operation="evaluation"):
                        if claim["request"].get("prechecked"):
                            mark_llm_quota_prechecked()
                        await _execute(service, repo, claim, credentials, request_config)
                else:
                    await _execute(service, repo, claim, credentials, request_config)
            except asyncio.CancelledError:
                run = service.db.get_run(run_id)
                if run and run["status"] not in ACTIVE_RUN_STATUSES:
                    await _notify_outcome(service, repo, claim, run)
                    finished = True
                raise
        run = service.db.get_run(run_id)
        if run and run["status"] not in ACTIVE_RUN_STATUSES:
            await _notify_outcome(service, repo, claim, run)
            finished = True
        return True
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat
        active_claim.reset(scope)
        repo.release(run_id, token, finished=finished)


async def recover_pending_runs(service: UnifiedEvaluationService, stop_event: asyncio.Event | None = None) -> int:
    """Drain one bounded page without ever registering the lifecycle task as a run."""
    count = 0
    for run_id in await asyncio.to_thread(RunDispatch(service.db).due):
        if stop_event and stop_event.is_set():
            break
        child = asyncio.create_task(dispatch_run(service, run_id))
        stopper = asyncio.create_task(stop_event.wait()) if stop_event is not None else None
        try:
            if stopper is not None:
                done, _ = await asyncio.wait(
                    {child, stopper}, return_when=asyncio.FIRST_COMPLETED
                )
                if child not in done:
                    child.cancel()
                    with suppress(asyncio.CancelledError):
                        await child
                    break
            count += await child
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current and current.cancelling():
                raise
        except Exception:  # noqa: BLE001 - leave transient recovery failures eligible for the next scan
            logger.warning("Could not resume evaluation {}", run_id)
        finally:
            if stopper is not None and not stopper.done():
                stopper.cancel()
                with suppress(asyncio.CancelledError):
                    await stopper
            if not child.done():
                child.cancel()
                with suppress(asyncio.CancelledError):
                    await child
    return count


async def run_recovery_worker(stop_event: asyncio.Event) -> None:
    """Lifecycle-owned recovery for the shared PostgreSQL store or existing per-user SQLite files."""
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend

    from .unified_evaluation_service import UnifiedEvaluationService

    while not stop_event.is_set():
        try:
            backend = await asyncio.to_thread(lambda: get_content_backend(load_comprehensive_config()))
            if backend and backend.backend_type == BackendType.POSTGRESQL:
                paths: list[str | None] = [None]
            else:
                paths = await asyncio.to_thread(lambda: [str(path) for path in pending_sqlite_files()])
            for path in paths:
                if stop_event.is_set():
                    break
                try:
                    # A cached service may still point at a store from before a config reload.
                    if path is None:
                        service = await asyncio.to_thread(UnifiedEvaluationService)
                    else:
                        service = await asyncio.to_thread(UnifiedEvaluationService, path)
                    try:
                        if service.db.backend is not backend or service.runner.db.backend is not backend:
                            logger.warning("Evaluations backend changed during recovery scan")
                            break
                        await service.initialize()
                        await recover_pending_runs(service, stop_event)
                    finally:
                        await service.shutdown()
                        if service.webhook_manager:
                            service.webhook_manager.db_adapter.close()
                except Exception:  # noqa: BLE001 - an unavailable user store cannot block other users
                    logger.warning("Could not resume one evaluation store")
        except Exception:  # noqa: BLE001 - retry an unavailable content store on the next pass
            logger.warning("Could not scan evaluation runs for recovery")
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=30)
