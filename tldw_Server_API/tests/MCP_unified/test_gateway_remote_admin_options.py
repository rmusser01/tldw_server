"""Remote CLI settings shared by runtime and policy operations."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from mcp_unified.gateway import cli
from mcp_unified.gateway.remote_admin import RemoteGatewayAdminConfig

pytestmark = pytest.mark.parametrize(
    ("command", "method"),
    [
        (["runtime-list"], "list_runtime_servers"),
        (["explain-policy", "--profile", "reader", "--tool", "search"], "explain_policy"),
        (["preview-profile-tools", "--profile", "reader"], "preview_profile_tools"),
    ],
)


@pytest.mark.parametrize("explicit", [True, False])
def test_remote_admin_options(
    command: list[str],
    method: str,
    explicit: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A URL selects remote policy mode, while an environment default needs --remote."""
    monkeypatch.setenv("MCP_UNIFIED_GATEWAY_URL", "https://default.example/mcp")
    monkeypatch.setenv("MCP_UNIFIED_GATEWAY_ADMIN_KEY", "fixture-value")
    client = Mock(spec=cli.RemoteGatewayAdminClient)
    getattr(client, method).return_value = {"operation": method}
    factory = Mock(return_value=client)
    monkeypatch.setattr(cli, "RemoteGatewayAdminClient", factory)
    args = command.copy()
    if explicit:
        args.extend(["--gateway-url", "https://override.example/mcp/"])
        args.extend(["--admin-header-name", "X-Admin", "--timeout-seconds", "1.25"])
        expected = RemoteGatewayAdminConfig("https://override.example/mcp", "X-Admin", "fixture-value", 1.25)
    else:
        if method != "list_runtime_servers":
            args.append("--remote")
        expected = RemoteGatewayAdminConfig("https://default.example/mcp", admin_key="fixture-value")

    assert cli.main(args) == 0
    factory.assert_called_once_with(expected)
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == {"operation": method}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "--gateway-url is required unless MCP_UNIFIED_GATEWAY_URL is set"),
        (["--gateway-url", "invalid"], "gateway_url must be an http or https URL"),
        (["--admin-header-name", " "], "admin_header_name is required"),
        (["--timeout-seconds", "0"], "timeout_seconds must be greater than zero"),
    ],
)
def test_remote_admin_errors_before_dispatch(
    command: list[str],
    method: str,
    options: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid remote settings produce a CLI error before constructing the client."""
    factory = Mock()
    monkeypatch.setattr(cli, "RemoteGatewayAdminClient", factory)
    monkeypatch.delenv("MCP_UNIFIED_GATEWAY_URL", raising=False)
    monkeypatch.setenv("MCP_UNIFIED_GATEWAY_ADMIN_KEY", "fixture-value")
    args = command.copy()
    if method != "list_runtime_servers":
        args.append("--remote")
    if options:
        monkeypatch.setenv("MCP_UNIFIED_GATEWAY_URL", "https://default.example/mcp")

    assert cli.main([*args, *options]) == 2
    factory.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err) == {"ok": False, "error": message}
