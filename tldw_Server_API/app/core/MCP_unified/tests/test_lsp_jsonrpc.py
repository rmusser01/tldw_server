import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp_unified.lsp import LspRuntimeConfig, LspToolError
from mcp_unified.lsp.jsonrpc import LspJsonRpcClient

pytestmark = pytest.mark.unit

FAKE_SERVER = Path(__file__).parent / "fixtures" / "fake_lsp_stdio_server.py"


async def _client(tmp_path: Path, *, config: LspRuntimeConfig | None = None) -> tuple[LspJsonRpcClient, Path]:
    trace_path = tmp_path / "trace.json"
    client = LspJsonRpcClient(
        argv=[sys.executable, str(FAKE_SERVER), str(trace_path)],
        workspace_root=tmp_path,
        config=config or LspRuntimeConfig(),
    )
    await client.start()
    return client, trace_path


async def test_initialize_uses_lsp_content_length_framing(tmp_path: Path):
    client, _ = await _client(tmp_path)
    try:
        result = await client.request("initialize", {"rootUri": tmp_path.as_uri()})
    finally:
        await client.close()

    assert "Content-Length:" in result["received_header"]
    assert result["capabilities"] == {}


async def test_requests_are_correlated_by_jsonrpc_id(tmp_path: Path):
    client, _ = await _client(tmp_path)
    try:
        first = await client.request("test/echo", {"value": "first"})
        second = await client.request("test/echo", {"value": "second"})
    finally:
        await client.close()

    assert first == {"value": "first", "request_id": 1}
    assert second == {"value": "second", "request_id": 2}


async def test_stderr_capture_is_bounded_and_redacted(tmp_path: Path):
    config = LspRuntimeConfig(max_stderr_bytes=48)
    client, _ = await _client(tmp_path, config=config)
    try:
        await client.request("test/stderr", {"message": f"failure in {tmp_path} " + ("x" * 200)})
        stderr_text = client.stderr_text(workspace_root=tmp_path)
    finally:
        await client.close()

    assert str(tmp_path) not in stderr_text
    assert "<workspace>" in stderr_text
    assert len(stderr_text) <= config.max_stderr_bytes


async def test_request_timeout_raises_backend_timeout(tmp_path: Path):
    config = LspRuntimeConfig(request_timeout_seconds=0.05, startup_timeout_seconds=1)
    client, _ = await _client(tmp_path, config=config)
    try:
        with pytest.raises(LspToolError) as exc:
            await client.request("test/sleep", {"seconds": 0.25})
    finally:
        await client.close()

    assert exc.value.reason_code == "backend_timeout"


async def test_close_sends_shutdown_and_exit_notifications(tmp_path: Path):
    client, trace_path = await _client(tmp_path)

    await client.request("initialize", {"rootUri": tmp_path.as_uri()})
    await client.close()

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert "shutdown" in trace["methods"]
    assert "exit" in trace["methods"]
    assert client.closed is True


async def test_server_to_client_request_with_colliding_id_replies_without_hijacking(tmp_path: Path):
    client, _ = await _client(tmp_path)
    try:
        result = await client.request("test/server_request_same_id", {})
    finally:
        await client.close()

    assert result["request_id"] == 1
    assert result["config_reply"] == {"jsonrpc": "2.0", "id": 1, "result": [None, None]}
    assert result["register_reply"] == {"jsonrpc": "2.0", "id": 1, "result": None}


def test_parse_content_length_rejects_oversized_payload():
    from mcp_unified.lsp.jsonrpc import _MAX_CONTENT_LENGTH_BYTES, _parse_content_length

    oversized = f"Content-Length: {_MAX_CONTENT_LENGTH_BYTES + 1}\r\n\r\n".encode("ascii")
    with pytest.raises(LspToolError) as exc:
        _parse_content_length(oversized)

    assert exc.value.reason_code == "backend_unhealthy"


def test_notification_queue_is_bounded(tmp_path: Path):
    from mcp_unified.lsp.jsonrpc import _MAX_QUEUED_NOTIFICATIONS

    client = LspJsonRpcClient(argv=[sys.executable, str(FAKE_SERVER)], workspace_root=tmp_path)
    for index in range(_MAX_QUEUED_NOTIFICATIONS + 25):
        client._handle_notification({"jsonrpc": "2.0", "method": "window/logMessage", "params": {"seq": index}})  # noqa: SLF001

    assert len(client._notifications) == _MAX_QUEUED_NOTIFICATIONS  # noqa: SLF001
    assert client._notifications[0]["params"]["seq"] == 25  # noqa: SLF001
    assert client._notifications[-1]["params"]["seq"] == _MAX_QUEUED_NOTIFICATIONS + 24  # noqa: SLF001


async def test_request_cancellation_cleans_up_pending_future(tmp_path: Path):
    config = LspRuntimeConfig(request_timeout_seconds=5.0, startup_timeout_seconds=1.0)
    client, _ = await _client(tmp_path, config=config)
    try:
        task = asyncio.create_task(client.request("test/sleep", {"seconds": 2.0}))
        for _ in range(50):
            if client._pending:  # noqa: SLF001
                break
            await asyncio.sleep(0.01)
        assert len(client._pending) == 1  # noqa: SLF001
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client._pending == {}  # noqa: SLF001
    finally:
        await client.close()
