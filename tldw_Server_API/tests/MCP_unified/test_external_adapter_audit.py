"""Check external adapter failures after reopening the persistent MCP audit store."""

import json

import pytest
from mcp_unified.federation.models import ExternalToolDefinition
from mcp_unified.gateway.external_runtime import GatewayExternalRuntimeError, GatewayExternalRuntimeManager

from tldw_Server_API.app.core.MCP_unified.tests.test_gateway_external_runtime import (
    InMemoryExternalRegistryStore,
    RecordingExternalTransport,
    _server,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "event_type", "reason"),
    [
        ("connect", "external_server.lifecycle", "external_server_start_failed"),
        ("call_tool", "external_tool.failed", "external_tool_call_failed"),
        ("list_tools", "external_server.discovery", "external_server_discovery_failed"),
        ("close", "external_server.lifecycle", "external_server_stopped"),
    ],
)
async def test_stored_adapter_failure_omits_private_text(operation, event_type, reason, tmp_path, monkeypatch):
    from mcp_unified.storage.sqlite import SQLiteMCPStore

    marker = "private-project-calendar"
    path = tmp_path / "gateway.db"
    audit = SQLiteMCPStore(path)
    transport = RecordingExternalTransport(server_id="research", tools=[ExternalToolDefinition(name="search")])
    manager = GatewayExternalRuntimeManager(
        external_registry_store=InMemoryExternalRegistryStore([_server()]),
        transport_factory=lambda _server: transport,
        audit_store=audit,
    )

    async def fail(*args, **kwargs):
        raise RuntimeError(marker)

    try:
        if operation != "connect":
            await manager.start_server("research")
        monkeypatch.setattr(transport, operation, fail)
        if operation == "connect":
            with pytest.raises(GatewayExternalRuntimeError):
                await manager.start_server("research")
        elif operation == "call_tool":
            with pytest.raises(GatewayExternalRuntimeError):
                await manager.execute_virtual_tool(
                    "ext.research.search",
                    {"query": "MCP"},
                    effective_policy={"external_server_grants": [{"server_id": "research"}]},
                )
        elif operation == "list_tools":
            await manager.refresh_server()
        else:
            await manager.stop_server("research")
    finally:
        audit.close()

    reopened = SQLiteMCPStore(path)
    try:
        events = await reopened.query_events(event_type=event_type)
    finally:
        reopened.close()
    payload = next(event.payload for event in events if event.payload["reason_code"] == reason)
    assert payload["server_id"] == "research"
    assert marker not in json.dumps(payload)
    if operation == "close":
        assert payload["close_error"] == "external_server_close_failed"
    else:
        assert payload["error_type"] == "RuntimeError"
        assert payload["error_message"] == reason
