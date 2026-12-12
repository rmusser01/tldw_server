"""Image arguments are excluded at framework capture and approval boundaries."""

import json
import re
import traceback

import pytest
from loguru import logger

from tldw_Server_API.app.core.MCP_unified.protocol_types import InvalidParamsException, RequestContext
from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol
from tldw_Server_API.app.core.MCP_unified.tool_execution.hooks import ToolExecutionHooks
from tldw_Server_API.app.core.MCP_unified.tool_execution.reporting import ToolExecutionReporter
from tldw_Server_API.tests.MCP_unified.test_mcp_hub_approval_service import _FakeApprovalRepo


@pytest.mark.parametrize("tool", ["web.image_sources", "private_alias"])
def test_image_hook_capture_excludes_arguments_hash_scope_and_metadata_before_copy(tool):
    class Private:
        def __deepcopy__(self, memo):
            pytest.fail("Private image data reached generic copying")

    hooks = ToolExecutionHooks(hook_manager=None, reporter=None, noncritical_exceptions=(Exception,))
    context = hooks._build_tool_hook_context(
        phase="pre",
        tool_name=tool,
        module_id="image_search",
        tool_def=None,
        tool_args={"image_base64": Private()},
        is_write=False,
        arguments_hash="private-digest",
        context=RequestContext("test", user_id="1", metadata={"private": Private()}),
        scope_payload={"url": Private()},
    )
    assert context.tool_args == {}
    assert context.arguments_hash is None
    assert context.scope_payload is None
    assert context.metadata == {}


def test_image_audit_does_not_capture_private_hash():
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    try:
        reporter = ToolExecutionReporter(
            recorder=None, metrics=None, tool_name_re=re.compile(".*"), noncritical_exceptions=(Exception,)
        )
        reporter.audit_tool_event(
            RequestContext("test", user_id="1"), "alias", "image_search", "success", 5, "private-digest"
        )
    finally:
        logger.remove(sink)
    assert records[-1]["extra"]["arguments_hash"] is None


def test_image_prevalidation_does_not_repair_override_or_expose_original_value():
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule

    protocol, _, _ = _protocol()
    module = ImageSearchModule.__new__(ImageSearchModule)
    raw = {"upload_id": 1, "_private": "image-secret"}
    with pytest.raises(InvalidParamsException) as exc:
        protocol._tool_execution_security.harden_and_sanitize_tool_arguments(module, raw)
    assert "image-secret" not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize(
    "tool,definition",
    [
        ("web.image_sources", None),
        ("alias", {"metadata": {"sensitive_image_arguments": True}}),
    ],
)
async def test_new_image_approval_is_safe_and_has_no_durable_scope_key(tool, definition):
    from tldw_Server_API.app.services.mcp_hub_approval_service import McpHubApprovalService

    repo = _FakeApprovalRepo()
    result = await McpHubApprovalService(repo=repo).evaluate_tool_call(
        effective_policy={"approval_mode": "ask_every_time"},
        tool_name=tool,
        tool_args={"image_base64": "private-image", "url": "https://example.org/signed?token=private"},
        context=RequestContext("approval", user_id="1"),
        tool_def=definition,
        is_write=False,
        within_effective_policy=True,
    )
    assert result["status"] == "approval_required"
    assert result["approval"]["reason"] == "image_approval_unavailable"
    assert not {"arguments_summary", "scope_context", "scope_key"}.intersection(result["approval"])
    assert "private" not in json.dumps(result)
    assert repo.decisions == []


async def test_exact_image_approval_allows_once_but_changed_image_never_matches():
    from tldw_Server_API.app.services.mcp_hub_approval_service import (
        McpHubApprovalService,
        _context_key_for_request,
        _scope_key_for_tool_call,
    )

    repo = _FakeApprovalRepo()
    evaluator = McpHubApprovalService(repo=repo)
    context = RequestContext("exact", user_id="1")
    arguments = {"upload_id": 1, "limit": 3}
    repo.decisions.append(
        {
            "id": 1,
            "approval_policy_id": None,
            "context_key": _context_key_for_request(context),
            "conversation_id": None,
            "tool_name": "web.image_sources",
            "scope_key": _scope_key_for_tool_call("web.image_sources", arguments),
            "decision": "approved",
            "consume_on_match": True,
        }
    )

    async def evaluate(raw):
        return await evaluator.evaluate_tool_call(
            effective_policy={"approval_mode": "ask_every_time"},
            tool_name="web.image_sources",
            tool_args=raw,
            context=context,
            tool_def=None,
            is_write=False,
            within_effective_policy=True,
        )

    assert (await evaluate({"upload_id": 2, "limit": 3}))["status"] == "approval_required"
    assert (await evaluate(arguments))["status"] == "allow"
    assert (await evaluate(arguments))["status"] == "approval_required"
    assert len(repo.decisions) == 1 and repo.decisions[0]["consumed_at"]


@pytest.mark.parametrize("phase", ["pre", "post"])
async def test_image_hook_failure_never_captures_exception_or_caller_locals(phase):
    class BrokenHooks:
        async def before_tool_call(self, context):
            raise RuntimeError("private-hook-detail")

        after_tool_call = before_tool_call

    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    hooks = ToolExecutionHooks(hook_manager=BrokenHooks(), reporter=None, noncritical_exceptions=(Exception,))
    kwargs = {
        "tool_name": "alias",
        "tool_args": {"image_base64": "private-image"},
        "module_id": "image_search",
        "tool_def": None,
        "is_write": False,
        "arguments_hash": "private-hash",
        "context": RequestContext("test", user_id="1"),
        "scope_payload": None,
    }
    try:
        if phase == "pre":
            from tldw_Server_API.app.core.MCP_unified.protocol_types import GovernanceDeniedError

            with pytest.raises(GovernanceDeniedError):
                await hooks.run_pre_tool_hooks(**kwargs)
        else:
            await hooks.run_post_tool_hooks(**kwargs, status="success", duration_ms=1)
    finally:
        logger.remove(sink)
    assert all(record["exception"] is None for record in records)
    assert "private" not in json.dumps([record["message"] for record in records])


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/research/image-staging/private-token",
        "/api/v1/research/image-sources",
        "/api/v1/mcp/tools/execute",
        "/api/v1/mcp/request/",
        "/api/v1/mcp/request/batch/private-suffix",
        "/api/v1/mcp/ws/private-suffix",
    ],
)
async def test_image_global_error_logs_exclude_exception_details_and_tracebacks(path):
    from starlette.requests import Request

    from tldw_Server_API.app.api.v1.utils.exception_handlers import global_unhandled_exception_handler

    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    request = Request({"type": "http", "method": "POST", "path": path, "headers": []})
    try:
        result = await global_unhandled_exception_handler(request, RuntimeError("private-error-body"))
    finally:
        logger.remove(sink)
    assert result.status_code == 500
    assert all(record["exception"] is None for record in records)
    assert "private" not in json.dumps([record["message"] for record in records])
    assert result.headers["cache-control"] == "no-store"


async def test_mcp_disconnect_logs_no_sensitive_envelope_suffix():
    from starlette.requests import ClientDisconnect, Request

    from tldw_Server_API.app.api.v1.utils.exception_handlers import client_disconnect_handler

    request = Request({"type": "http", "method": "POST", "path": "/api/v1/mcp/request/private-suffix", "headers": []})
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    try:
        result = await client_disconnect_handler(request, ClientDisconnect())
    finally:
        logger.remove(sink)
    assert result.status_code == 499 and result.headers.get("cache-control") == "no-store"
    assert records and "private" not in "".join(record["message"] for record in records)


async def test_image_governance_preserves_scoped_deny_without_private_capture(tmp_path):
    from tldw_Server_API.app.core.Governance.service import GovernanceService
    from tldw_Server_API.app.core.Governance.store import GovernanceStore
    from tldw_Server_API.app.core.MCP_unified.protocol_types import GovernanceDeniedError

    store = GovernanceStore(sqlite_path=str(tmp_path / "governance.db"))
    await store.ensure_schema()
    async with store._connect() as db:
        await db.execute(
            "INSERT INTO governance_rules (org_id, category, title, action, priority) VALUES (?, ?, ?, ?, ?)",
            (12, "general", "Scoped deny", "deny", 10),
        )
        await db.commit()
    service = GovernanceService(store=store)
    captured = []
    original = service.validate_change

    async def capture(**kwargs):
        captured.append(kwargs)
        return await original(**kwargs)

    service.validate_change = capture
    protocol, _, _ = _protocol()
    protocol._tool_execution_security._governance_service = service
    with pytest.raises(GovernanceDeniedError):
        await protocol._tool_execution_security._run_governance_preflight(
            tool_name="alias",
            tool_args={"image_base64": "private-image"},
            tool_def={"metadata": {"sensitive_image_arguments": True}},
            context=RequestContext("scope", user_id="1", metadata={"org_id": 12, "private": "private-image"}),
            resolve_governance_rollout_mode=lambda metadata: "enforce",
        )
    assert captured[0]["metadata"] == {"org_id": 12}
    assert "private-image" not in json.dumps(captured)


@pytest.mark.parametrize("tool", ["web.image_sources", "alias"])
async def test_protocol_image_failure_excludes_original_exception_from_sdk_spans_and_logs(tool, monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from tldw_Server_API.app.core.MCP_unified.protocol import MCPRequest
    from tldw_Server_API.app.core.Metrics.telemetry import TelemetryManager

    protocol, module, _ = _protocol()
    module.name = "image_search"
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    manager = TelemetryManager.__new__(TelemetryManager)
    manager.get_tracer = lambda: provider.get_tracer("image-test")
    protocol.dependencies.telemetry_provider = manager

    async def failed(arguments, context):
        raise RuntimeError(arguments["arguments"]["image_base64"])

    protocol.handlers["tools/call"] = failed
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    try:
        response = await protocol.process_request(
            MCPRequest(
                id="privacy",
                method="tools/call",
                params={"name": tool, "arguments": {"image_base64": "private-image-body"}},
            ),
            RequestContext("privacy", user_id="u1"),
        )
    finally:
        logger.remove(sink)
    assert response.error is not None
    assert all(record["exception"] is None for record in records)
    assert "private-image-body" not in json.dumps([record["message"] for record in records])
    spans = exporter.get_finished_spans()
    assert spans and all("private-image-body" not in span.to_json() for span in spans)
    provider.shutdown()


def test_image_approval_scope_binds_every_original_argument_and_rejects_legacy_scope():
    from tldw_Server_API.app.services.mcp_hub_approval_service import _scope_key_for_tool_call

    inputs = [
        {"image_url": "https://example.org/a"},
        {"image_url": "https://example.org/b"},
        {"upload_id": 1},
        {"upload_id": 2},
        {"image_base64": "YWJj", "mime_type": "image/png"},
        {"image_base64": "YWJk", "mime_type": "image/png"},
        {"upload_id": 1, "limit": 5},
        {"upload_id": 1, "backend": "other"},
        {"upload_id": 1, "query": "extra"},
    ]
    keys = [_scope_key_for_tool_call("web.image_sources", raw) for raw in inputs]
    assert len(set(keys)) == len(inputs)
    assert "tool:web.image_sources" not in keys
    assert keys[0] == _scope_key_for_tool_call("web.image_sources", inputs[0])


@pytest.mark.parametrize("batch", [False, True])
async def test_server_http_failures_do_not_log_or_chain_private_image_exceptions(batch):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.MCP_unified.protocol import MCPRequest
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer

    server = MCPServer()

    async def broken(*args, **kwargs):
        raise RuntimeError("private-image-body")

    server.protocol.process_request = broken
    request = MCPRequest(
        id="private",
        method="tools/call",
        params={"name": "web.image_sources", "arguments": {"image_base64": "private-image-body"}},
    )
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    try:
        with pytest.raises(HTTPException) as error:
            if batch:
                await server.handle_http_batch([request], user_id="1")
            else:
                await server.handle_http_request(request, user_id="1")
    finally:
        logger.remove(sink)
    assert "private-image-body" not in json.dumps([record["message"] for record in records])
    assert error.value.__cause__ is None and error.value.__suppress_context__
