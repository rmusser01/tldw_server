"""Exercise request-loop progress and mandatory embedding A/B audit errors."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException, Response

import tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_embeddings_abtest as abtest_endpoints
import tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_unified as evals_endpoints
from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
    EmbeddingsABTestCreateRequest,
    EmbeddingsABTestRunRequest,
)
from tldw_Server_API.app.core.Audit.unified_audit_service import MandatoryAuditWriteError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Evaluations import (
    audit_adapter,
    embeddings_abtest_jobs,
    embeddings_abtest_service,
    unified_evaluation_service,
)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "inline", "queued", "json", "csv", "delete"])
@pytest.mark.parametrize("write_error", [False, True])
async def test_abtest_awaits_mandatory_audit_on_request_loop(
    monkeypatch: pytest.MonkeyPatch, action: str, write_error: bool
) -> None:
    """Keep the handler pending while the same loop makes independent progress."""
    monkeypatch.setenv("TESTING", "true" if action == "inline" else "false")
    owner = User(id=17, username="owner", is_active=True)
    principal = AuthPrincipal(kind="user", user_id=17, roles=["admin"], is_admin=True)
    config = {"arms": [{"provider": "local", "model": "a"}], "retrieval": {"k": 1}, "queries": [{"text": "hello"}]}
    request = EmbeddingsABTestCreateRequest(name="experiment", config=config)
    db = Mock()
    db.create_or_get_abtest.return_value = ("ab1", False)
    db.get_abtest.return_value = {"test_id": "ab1"}
    db.resolve_abtest_run_config.return_value = request.config
    db.list_abtest_results.return_value = ([], 0)
    monkeypatch.setattr(
        unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda uid: SimpleNamespace(db=db)
    )
    jobs = Mock()
    jobs.create_job.return_value = {"uuid": "job1"}
    monkeypatch.setattr(embeddings_abtest_jobs, "abtest_jobs_manager", lambda: jobs)
    runner = AsyncMock()
    monkeypatch.setattr(embeddings_abtest_service, "run_abtest_full", runner)
    monkeypatch.setattr(embeddings_abtest_service, "cleanup_abtest_resources", lambda *a, **kw: {"abtests_deleted": 1})

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = asyncio.Event()
    flushed = []

    async def flush(*, raise_on_failure: bool) -> None:
        flushed.append((asyncio.get_running_loop(), raise_on_failure))
        if asyncio.get_running_loop() is loop:
            entered.set()
            await release.wait()
        if write_error:
            raise OSError("audit unavailable")

    audit = SimpleNamespace(log_event=AsyncMock(), flush=flush)
    monkeypatch.setattr(
        audit_adapter, "get_or_create_audit_service_for_user_id_optional", AsyncMock(return_value=audit)
    )

    common = {"current_user": owner, "idempotency_key": None}
    if action == "create":
        call = abtest_endpoints.create_embeddings_abtest(request, **common)
        expected = ("evaluation_create", "evaluation", "ab1", {"name": "experiment", "type": "embeddings_abtest"})
    elif action in {"inline", "queued"}:
        call = abtest_endpoints.run_embeddings_abtest(
            "ab1", EmbeddingsABTestRunRequest(config=config), principal=principal, media_db=None, **common
        )
        expected = (
            "run_create",
            "evaluation_run",
            "ab1" if action == "inline" else "job1",
            {"eval_id": "ab1", "target_model": "embeddings_abtest"},
        )
    elif action == "delete":
        call = evals_endpoints.delete_embeddings_abtest("ab1", Response(), **common)
        expected = ("evaluation_delete", "evaluation", "ab1", None)
    else:
        call = evals_endpoints.export_embeddings_abtest("ab1", principal=principal, format=action, **common)
        expected = (
            "evaluation_export",
            "evaluation",
            "ab1",
            {"type": "embeddings_abtest", "format": action, "total": 0},
        )

    task = asyncio.create_task(call)
    waiting = asyncio.create_task(entered.wait())
    try:
        await asyncio.wait((task, waiting), timeout=2, return_when=asyncio.FIRST_COMPLETED)
        assert flushed == [(loop, True)]
        assert waiting.done() and not task.done()
        runner.assert_not_awaited()
        audit.log_event.assert_awaited_once()
        event = audit.log_event.await_args.kwargs
        assert event["context"].user_id == "17"
        assert (event["action"], event["resource_type"], event["resource_id"], event["metadata"]) == expected
    finally:
        release.set()
        waiting.cancel()
        await asyncio.gather(waiting, task, return_exceptions=True)

    if write_error:
        if action == "queued":
            with pytest.raises(HTTPException) as error:
                await task
            assert error.value.status_code == 500
            assert isinstance(error.value.__cause__, MandatoryAuditWriteError)
        else:
            with pytest.raises(MandatoryAuditWriteError):
                await task
        runner.assert_not_awaited()
    else:
        await task
        if action == "inline":
            runner.assert_awaited_once()
    audit.log_event.assert_awaited_once()
    assert flushed == [(loop, True)]
