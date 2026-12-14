"""Model-only Skills execution through the actual module admission boundary."""

import asyncio
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from loguru import logger

from tldw_Server_API.app.core.Context_Integrity.models import ContextIntegrityBootState
from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityResolver
from tldw_Server_API.app.core.DB_Management.chacha import skill_execution
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.execution_outcomes import BreakerAction, ExpectedToolFailure
from tldw_Server_API.app.core.MCP_unified.interfaces.model_completion import (
    ModelCompletionCapabilities,
    ModelCompletionFailure,
    ModelCompletionResult,
    ModelFailureDomain,
    ModelResponseIssue,
)
from tldw_Server_API.app.core.MCP_unified.modules.base import AdmittedModuleOperation, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import skills_runner_module as runner
from tldw_Server_API.app.core.MCP_unified.protocol_types import AuthenticatedExecutionScope, RequestContext
from tldw_Server_API.app.core.MCP_unified.tool_execution.security import ToolExecutionSecurity
from tldw_Server_API.app.core.Skills import execution_snapshot as snapshots
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

pytestmark = pytest.mark.unit


@pytest.fixture
def port():
    port = Mock()
    port.capabilities = ModelCompletionCapabilities(True, True, True, True, True)
    port.is_healthy.return_value = True
    port.complete = AsyncMock(return_value=ModelCompletionResult(" result "))
    port.shutdown = AsyncMock()
    port.wait_for_shutdown_completion = AsyncMock()
    return port


@pytest.fixture
def config(port):
    return ModuleConfig(
        name="skills_runner",
        timeout_seconds=75,
        max_retries=0,
        max_concurrent=1,
        settings={"provider": "fixed", "model": "fixed"},
        model_completion_port=port,
        skill_integrity_resolver=lambda: None,
    )


@pytest.fixture
def ctx(tmp_path):
    return RequestContext(
        "test",
        user_id="42",
        db_paths={"chacha": str(tmp_path / "42" / "ChaChaNotes.db")},
        metadata={"user_id": "11", "active_team_id": 22, "active_org_id": 33},
        server_auth_scope=AuthenticatedExecutionScope(active_team_id=7, active_org_id=8),
    )


@pytest.fixture
def capture(monkeypatch):
    load = Mock(return_value=snapshots.SkillRunSnapshot("review", 2, "Task: $ARGUMENTS"))
    monkeypatch.setattr(snapshots, "load_skill_run_snapshot", load)
    return load


@pytest.fixture
async def module(config):
    instance = runner.SkillsRunnerModule(config)
    await instance.initialize()
    try:
        yield instance
    finally:
        await instance.shutdown()


async def invoke(module, ctx, **values):
    return await module.execute_with_circuit_breaker(
        module.execute_tool, "skills.run", {"skill_name": "review", **values}, ctx
    )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("max_retries", 1),
        ("max_retries", False),
        ("max_concurrent", 0),
        ("max_concurrent", True),
        ("timeout_seconds", 70),
        ("timeout_seconds", 75.0),
        ("settings", {"provider": "fixed"}),
        ("model_completion_port", None),
        ("skill_integrity_resolver", None),
    ],
)
async def test_init_rejects_unsafe_configuration(config, field, invalid, port):
    setattr(config, field, invalid)
    with pytest.raises(ValueError):
        await runner.SkillsRunnerModule(config).initialize()
    port.complete.assert_not_called()


async def test_catalog_and_validation(module, ctx, capture, port):
    (tool,) = await module.get_tools()
    assert tool["name"] == "skills.run"
    assert tool["inputSchema"]["additionalProperties"] is False
    assert tool["inputSchema"]["required"] == ["skill_name"]
    assert tool["annotations"]["readOnlyHint"] is False
    assert all(tool["metadata"][key] for key in ("write_capable", "uses_network", "rate_limit_fail_closed"))
    assert module.is_write_tool_call("skills.run", {}, None)
    assert module.is_write_tool_def(tool)
    for invalid in ("Review", "x ", " a", "\n", "a" * 65, 42, False, None):
        with pytest.raises(ValueError):
            module.validate_tool_arguments("skills.run", {"skill_name": invalid})
    for invalid in ("\x00", "\x0c", "\x1f", "\x7f", "\x90", "\ud800", "a" * 10001, 1, {}, None):
        with pytest.raises(ValueError):
            module.validate_tool_arguments("skills.run", {"skill_name": "review", "arguments": invalid})
    for key in ("provider", "model", "timeout", "tools", "messages", "system_prompt", "headers"):
        with pytest.raises(ValueError):
            module.validate_tool_arguments("skills.run", {"skill_name": "review", key: "override"})
    capture.assert_not_called()
    port.complete.assert_not_called()


async def test_scoped_identity_verbatim_input_and_exact_result(module, ctx, capture, port):
    raw = "SELECT * FROM jobs; -- \r\n\tDROP TABLE example"
    preparation = ToolExecutionSecurity(
        dependencies=Mock(),
        tool_name_re=re.compile(r".+"),
        prepared_call_secret=bytes(32),
        noncritical_exceptions=(ValueError, TypeError),
    )
    params = {"arguments": raw, "skill_name": "review"}
    assert preparation.harden_and_sanitize_tool_arguments(module, params, tool_name="skills.run") == params
    assert module.sanitize_input({"arguments": raw, "skill_name": "review"})["arguments"] == raw
    result = await invoke(module, ctx, arguments=raw)
    assert result == {
        "status": "completed",
        "skill_name": "review",
        "skill_version": 2,
        "execution_mode": "fork",
        "output": " result ",
        "tools_used": 0,
        "supporting_files_used": False,
        "dry_run": False,
    }
    capture.assert_called_once()
    assert capture.call_args.kwargs["user_id"] == 42
    assert capture.call_args.kwargs["db_path"] == Path(ctx.db_paths["chacha"])
    port.complete.assert_awaited_once()
    req, identity = port.complete.call_args.args
    assert req.system_prompt.endswith("Task: " + raw)
    assert (identity.user_id, identity.active_team_id, identity.active_organization_id) == (42, 7, 8)
    assert uuid.UUID(identity.execution_id).version == 4
    ctx.server_auth_scope = None
    await invoke(module, ctx, arguments="\U0001f4dd" * 10000)
    second = port.complete.call_args.args[1]
    assert second.execution_id != identity.execution_id
    assert second.active_team_id is second.active_organization_id is None


async def test_cancellation_requested_while_rendering_prevents_dispatch(module, ctx, capture, port, monkeypatch):
    render = runner.render_skill_request

    def cancelled(*args):
        asyncio.current_task().cancel()
        return render(*args)

    monkeypatch.setattr(runner, "render_skill_request", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(invoke(module, ctx))
    port.complete.assert_not_called()


async def test_malformed_identity_and_missing_explicit_fields(module, ctx, capture, port):
    for invalid in ("0", "01", "-1", "+1", "1 ", "\u0661", "", True, 1.0, None):
        ctx.user_id = invalid
        with pytest.raises(PermissionError):
            await module.execute_tool("skills.run", {"skill_name": "review"}, ctx)
    ctx.user_id = "42"
    ctx.server_auth_scope = {"active_team_id": 7}
    with pytest.raises(PermissionError):
        await invoke(module, ctx)
    ctx.server_auth_scope = None
    ctx.metadata["db_paths"] = ctx.db_paths
    ctx.db_paths = {"chacha": "relative.db"}
    with pytest.raises(PermissionError):
        await invoke(module, ctx)
    capture.assert_not_called()
    port.complete.assert_not_called()


@pytest.mark.parametrize(
    ("reason", "public", "counted"),
    [
        ("NOT_FOUND", "skill_not_found", False),
        ("CHANGED", "skills_unavailable", False),
        ("UNAVAILABLE", "skills_unavailable", False),
        ("INTEGRITY_UNAVAILABLE", "skills_unavailable", True),
        ("REQUIRES_FORK", "skill_run_requires_fork", False),
        ("TOOLS_UNSUPPORTED", "skill_run_tools_unsupported", False),
        ("MODEL_SELECTOR_UNSUPPORTED", "skill_run_model_selector_unsupported", False),
    ],
)
async def test_snapshot_mapping(module, ctx, capture, port, reason, public, counted):
    capture.side_effect = snapshots._SnapshotError(snapshots._SnapshotFailure[reason])
    with pytest.raises(ExpectedToolFailure) as caught:
        await invoke(module, ctx)
    assert caught.value.reason_code == public
    assert (caught.value.breaker_action is BreakerAction.RECORD_FAILURE) == counted
    port.complete.assert_not_called()


@pytest.mark.parametrize(
    ("code", "domain", "issue", "public"),
    [
        ("model_policy_refused", "REQUEST", None, "llm_policy_refused"),
        ("provider_disabled", "CREDENTIAL_SCOPE", None, "llm_policy_refused"),
        ("model_denied", "CREDENTIAL_SCOPE", None, "llm_policy_refused"),
        ("model_not_allowed", "CREDENTIAL_SCOPE", None, "llm_policy_refused"),
        ("model_quota_exceeded", "REQUEST", None, "skill_run_quota_exceeded"),
        ("model_egress_denied", "REQUEST", None, "skill_run_egress_denied"),
        ("model_completion_timeout", "REQUEST", None, "skill_run_timeout"),
        ("model_response_invalid", "REQUEST", None, "skill_run_invalid_provider_response"),
        ("invalid_model_output", "REQUEST", None, "skill_run_invalid_provider_response"),
        ("invalid_model_output", "REQUEST", ModelResponseIssue.UNEXPECTED_TOOL_CALL, "skill_run_unexpected_tool_call"),
        ("invalid_model_output", "REQUEST", ModelResponseIssue.OUTPUT_TOO_LARGE, "skill_run_output_too_large"),
        (
            "model_response_invalid",
            "REQUEST",
            ModelResponseIssue.ENVELOPE_TOO_LARGE,
            "skill_run_provider_response_too_large",
        ),
        ("model_response_rejected", "REQUEST", None, "skill_run_provider_unavailable"),
        ("model_credentials_invalid", "CREDENTIAL_SCOPE", None, "skill_run_provider_unavailable"),
        ("model_transport_unavailable", "SHARED_INFRASTRUCTURE", None, "skill_run_provider_unavailable"),
        ("model_completion_cleanup_incomplete", "SHARED_INFRASTRUCTURE", None, "skill_run_provider_unavailable"),
    ],
)
async def test_one_dispatch_and_fixed_failure_catalog(module, ctx, capture, port, code, domain, issue, public):
    port.complete.side_effect = ModelCompletionFailure(code, ModelFailureDomain[domain], response_issue=issue)
    with pytest.raises(ExpectedToolFailure) as caught:
        await invoke(module, ctx)
    assert caught.value.reason_code == public
    assert (caught.value.breaker_action is BreakerAction.RECORD_FAILURE) == (domain == "SHARED_INFRASTRUCTURE")
    port.complete.assert_awaited_once()


async def test_prompt_overflow_and_lost_capability_do_not_dispatch(module, ctx, capture, port):
    capture.return_value = snapshots.SkillRunSnapshot("review", 1, "$ARGUMENTS" * 100)
    with pytest.raises(ExpectedToolFailure, match="skill_run_prompt_too_large"):
        await invoke(module, ctx, arguments="a" * 1000)
    port.capabilities = ModelCompletionCapabilities(True, True, False, True, True)
    with pytest.raises(ExpectedToolFailure, match="skill_run_provider_unavailable"):
        await invoke(module, ctx)
    port.complete.assert_not_called()


@pytest.mark.parametrize("release_mode", ["success", "failure", "cancel"])
async def test_real_snapshot_checkout_released_before_port(module, ctx, monkeypatch, port, config, release_mode):
    path = Path(ctx.db_paths["chacha"])
    monkeypatch.setenv("USER_DB_BASE_DIR", str(path.parent.parent))
    directory = path.parent / "skills" / "review"
    directory.mkdir(parents=True)
    raw = b"---\ncontext: fork\n---\nReal $ARGUMENTS"
    (directory / "SKILL.md").write_bytes(raw)
    db = CharactersRAGDB(path, client_id="42")
    try:
        service = SkillsService(42, path.parent, db)
        resolver = ContextIntegrityResolver(ContextIntegrityBootState("enforce", False, None, None))
        resolver.approve_asset_digest(
            service._skill_asset_id("review"), digest=service._skill_digest("review", {"SKILL.md": raw})
        )
    finally:
        db.close_all_connections()
    monkeypatch.setattr(config, "skill_integrity_resolver", lambda: resolver)
    original = skill_execution.skill_execution_database
    events = []
    loop = asyncio.get_running_loop()
    closing = asyncio.Event()
    resume = threading.Event()

    @contextmanager
    def tracked(*args, **kwargs):
        with original(*args, **kwargs) as checkout:
            yield checkout
            if release_mode == "cancel":
                loop.call_soon_threadsafe(closing.set)
                resume.wait(5)
        events.append("released")
        if release_mode == "failure":
            raise OSError("private close failure")

    monkeypatch.setattr(skill_execution, "skill_execution_database", tracked)

    async def complete(request, identity):
        assert events == ["released"]
        assert request.system_prompt.endswith("Real data")
        return ModelCompletionResult("ok")

    port.complete.side_effect = complete
    if release_mode == "cancel":
        call = asyncio.create_task(invoke(module, ctx, arguments="data"))
        try:
            await asyncio.wait_for(closing.wait(), 3)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            assert events == []
        finally:
            resume.set()
            await module.shutdown()
        assert events == ["released"]
        port.complete.assert_not_called()
        return
    if release_mode == "failure":
        with pytest.raises(ExpectedToolFailure, match="skills_unavailable"):
            await invoke(module, ctx, arguments="data")
        assert events == ["released"]
        port.complete.assert_not_called()
        return
    assert (await invoke(module, ctx, arguments="data"))["skill_version"] == 1


@pytest.mark.parametrize("phase", ["queue", "admission"])
async def test_remaining_deadline_after_wait_includes_reserve(module, ctx, capture, port, phase):
    started = asyncio.Event()
    resume = asyncio.Event()

    async def admit():
        if phase == "admission":
            started.set()
            await resume.wait()

    if phase == "queue":
        await module._semaphore.acquire()
    module.config.timeout_seconds = 66.02

    async def call():
        if phase == "queue":
            started.set()
        with pytest.raises(ExpectedToolFailure, match="skills_unavailable"):
            await module.execute_with_circuit_breaker(
                AdmittedModuleOperation(admit, module.execute_tool), "skills.run", {"skill_name": "review"}, ctx
            )
        assert module.execution_deadline() is None

    task = asyncio.create_task(call())
    await started.wait()
    await asyncio.sleep(0.04)
    resume.set()
    if phase == "queue":
        module._semaphore.release()
    await task
    capture.assert_not_called()
    port.complete.assert_not_called()


async def test_shortened_snapshot_and_post_render_budget(module, ctx, capture, port, monkeypatch):
    before = time.monotonic()
    module.config.timeout_seconds = 66.5
    render = runner.render_skill_request
    loop = asyncio.get_running_loop()
    original_time = loop.time

    def consume(*args):
        result = render(*args)
        monkeypatch.setattr(loop, "time", lambda: original_time() + 1)
        return result

    monkeypatch.setattr(runner, "render_skill_request", consume)
    with pytest.raises(ExpectedToolFailure, match="skills_unavailable"):
        await invoke(module, ctx)
    assert 0 < capture.call_args.kwargs["deadline"] - before < 0.6
    port.complete.assert_not_called()


@pytest.mark.parametrize("end", ["cancel", "timeout", "shutdown"])
async def test_abandoned_workers_keep_capacity_until_release(module, ctx, capture, port, end):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def blocked(**kwargs):
        loop.call_soon_threadsafe(started.set)
        release.wait(5)
        if end == "cancel":
            return snapshots.SkillRunSnapshot("review", 1, "late result")
        raise RuntimeError("private database error")

    capture.side_effect = blocked
    if end == "timeout":
        module.config.timeout_seconds = 66.2
    task = asyncio.create_task(invoke(module, ctx))
    await asyncio.wait_for(started.wait(), 2)
    shutdown = None
    try:
        if end == "shutdown":
            shutdown = asyncio.create_task(module.shutdown())
            await asyncio.sleep(0)
            assert not shutdown.done()
        else:
            if end == "cancel":
                task.cancel()
            with pytest.raises(asyncio.CancelledError if end == "cancel" else ExpectedToolFailure):
                await task
            with pytest.raises(ExpectedToolFailure, match="skills_unavailable"):
                await invoke(module, ctx)
        assert capture.call_args.kwargs["stop"].is_set()
        capture.assert_called_once()
    finally:
        release.set()
    if shutdown:
        await shutdown
        with pytest.raises(ExpectedToolFailure):
            await task
    else:
        await module.shutdown()
    port.shutdown.assert_awaited_once()
    port.wait_for_shutdown_completion.assert_awaited_once()
    port.complete.assert_not_called()


async def test_cancel_during_port_is_not_retried_or_translated(module, ctx, capture, port):
    started = asyncio.Event()

    async def complete(*args):
        started.set()
        await asyncio.Event().wait()

    port.complete.side_effect = complete
    call = asyncio.create_task(invoke(module, ctx))
    await asyncio.wait_for(started.wait(), 2)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    port.complete.assert_awaited_once()


async def test_timely_receipt_is_owned_by_port_not_retimed_by_runner(config, ctx, capture, port):
    caller = asyncio.current_task()
    config.settings["run_timeout_seconds"] = 1
    module = runner.SkillsRunnerModule(config)
    await module.initialize()

    async def complete(*args):
        assert asyncio.current_task() is caller
        receipt = ModelCompletionResult("paid")
        await asyncio.sleep(1.05)  # Cleanup crosses the port's run deadline.
        return receipt

    port.complete.side_effect = complete
    try:
        assert (await invoke(module, ctx))["output"] == "paid"
        port.complete.assert_awaited_once()
    finally:
        await module.shutdown()


@pytest.mark.parametrize("phase", ["queue", "admission"])
async def test_admission_does_not_wait_through_reserved_time_or_count_timeout(module, ctx, port, capture, phase):
    module.config.timeout_seconds = 66.05
    if phase == "queue":
        await module._semaphore.acquire()

    async def admit():
        await asyncio.Event().wait()

    try:
        with pytest.raises(ExpectedToolFailure, match="skills_unavailable"):
            await asyncio.wait_for(
                module.execute_with_circuit_breaker(
                    AdmittedModuleOperation(admit, module.execute_tool), "skills.run", {"skill_name": "review"}, ctx
                ),
                timeout=1,
            )
    finally:
        if phase == "queue":
            module._semaphore.release()
    assert module._circuit_breaker.failure_count == 0
    capture.assert_not_called()
    port.complete.assert_not_called()


async def test_unavailable_storage_is_breaker_neutral(module, ctx, capture, port):
    ctx.metadata["db_paths"] = ctx.db_paths.copy()
    ctx.db_paths.clear()
    with pytest.raises(ExpectedToolFailure) as caught:
        await invoke(module, ctx)
    assert caught.value.reason_code == "skills_unavailable"
    assert module._circuit_breaker.failure_count == 0
    capture.assert_not_called()
    port.complete.assert_not_called()


async def test_port_containment_invalidates_health_immediately(module, port):
    assert (await module.health_check()).is_healthy
    port.is_healthy.return_value = False
    assert not (await module.health_check()).is_operational
    port.is_healthy.return_value = True
    assert (await module.health_check()).is_healthy


@pytest.mark.parametrize("pending_protocol", [False, True])
async def test_server_defers_abandoned_worker_without_blocking_port_drain(
    module, ctx, capture, port, monkeypatch, pending_protocol
):
    from tldw_Server_API.app.core.MCP_unified import server

    host = server.MCPServer()
    protocol_drained = asyncio.Event()
    host.protocol = Mock(
        shutdown=AsyncMock(),
        has_pending_shutdown_work=pending_protocol,
        wait_for_shutdown_completion=protocol_drained.wait,
    )
    monkeypatch.setattr(server, "_DEFERRED_MODULE_SHUTDOWN_WAIT_SECONDS", 0.05)
    host.module_registry = Mock(shutdown_all=AsyncMock(side_effect=module.shutdown))
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def blocked(**kwargs):
        loop.call_soon_threadsafe(started.set)
        release.wait(5)
        return snapshots.SkillRunSnapshot("review", 1, "late")

    capture.side_effect = blocked
    call = asyncio.create_task(invoke(module, ctx))
    await asyncio.wait_for(started.wait(), 2)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    closing = asyncio.create_task(host.shutdown())
    try:
        await asyncio.wait({closing}, timeout=0.5)
        assert closing.done()
        if pending_protocol:
            host.protocol.has_pending_shutdown_work = False
            protocol_drained.set()
            closing = asyncio.create_task(host.shutdown())
            await asyncio.wait({closing}, timeout=0.5)
            assert closing.done()
            await asyncio.sleep(0)
        port.wait_for_shutdown_completion.assert_awaited_once()
        assert not await host.wait_for_shutdown_completion(timeout_seconds=0.01)
    finally:
        protocol_drained.set()
        release.set()
        await closing
        assert await host.wait_for_shutdown_completion(timeout_seconds=2)
    port.complete.assert_not_called()
    host.module_registry.shutdown_all.assert_awaited_once()


async def test_deadline_is_scoped_to_admitted_task(module, ctx, capture, port):
    async def inspect_child():
        return module.execution_deadline()

    async def check():
        assert module.execution_deadline() is not None
        assert await asyncio.create_task(inspect_child()) is None

    await module.execute_with_circuit_breaker(check)
    assert module.execution_deadline() is None
    with pytest.raises(ExpectedToolFailure, match="skills_unavailable"):
        await module.execute_tool("skills.run", {"skill_name": "review"}, ctx)
    capture.assert_not_called()
    port.complete.assert_not_called()


async def test_unknown_port_failure_does_not_surface_private_text(module, ctx, capture, port):
    messages = []
    sink = logger.add(messages.append, level="DEBUG")
    try:
        port.complete.side_effect = RuntimeError("private transport text")
        with pytest.raises(RuntimeError, match="^Model completion failed$"):
            await invoke(module, ctx, arguments="private prompt text")
    finally:
        logger.remove(sink)
    assert "private" not in "".join(messages)
    port.complete.assert_awaited_once()


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("x" * 20001, "skill_run_output_too_large"),
        ("private\x1b", "skill_run_invalid_provider_response"),
        ("\ud800", "skill_run_invalid_provider_response"),
    ],
    ids=["oversized", "control", "surrogate"],
)
async def test_no_invalid_or_oversized_output_after_postprocessing(module, ctx, capture, port, text, reason):
    port.complete.return_value = ModelCompletionResult(text)
    with pytest.raises(ExpectedToolFailure, match=reason):
        await invoke(module, ctx)
    port.complete.assert_awaited_once()
