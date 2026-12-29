"""Exercise native runner acquisition with real subprocesses and stdio RPC."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import config, runner_client
from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import (
    ACPMessage,
    ACPResponseError,
    ACPTransportError,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient

pytestmark = [pytest.mark.integration, pytest.mark.asyncio, pytest.mark.timeout(20)]

# Keep the peer alive even after rejection so process liveness cannot indicate
# handshake success. The parent controls the reply using a second wire frame.
_PEER = """
import json
import sys

request = json.loads(sys.stdin.readline())
if request["method"] != "initialize":
    sys.exit(1)
print(json.dumps({"jsonrpc": "2.0", "method": "initializing"}), flush=True)
action = sys.argv[1]
if action == "wait":
    action = json.loads(sys.stdin.readline())["method"]
if action == "exit":
    sys.exit(2)
reply = {"jsonrpc": "2.0", "id": request["id"]}
if action == "reject":
    reply["error"] = {"code": -32001, "message": "rejected initialize"}
else:
    reply["result"] = {"protocolVersion": 1, "agentCapabilities": {"ready": True}}
print(json.dumps(reply), flush=True)
sys.stdin.read()
"""

RunnerPair = tuple[ACPRunnerClient, ACPRunnerClient]


@pytest.fixture
async def runners(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[RunnerPair]:
    """Isolate the singleton and provide a gated peer followed by a healthy peer."""

    def runner(mode: str) -> ACPRunnerClient:
        return ACPRunnerClient(
            config.ACPRunnerConfig(
                command=sys.executable,
                args=["-c", _PEER, mode],
                startup_timeout_sec=0,
            )
        )

    pair = (runner("wait"), runner("accept"))
    candidates = iter(pair)
    monkeypatch.setattr(config, "load_acp_sandbox_config", config.ACPSandboxConfig)
    monkeypatch.setattr(runner_client, "_runner_client", None)
    monkeypatch.setattr(runner_client, "_runner_lock", asyncio.Lock())
    monkeypatch.setattr(ACPRunnerClient, "from_config", lambda: next(candidates))
    try:
        yield pair
    finally:
        for candidate in pair:
            await candidate.shutdown()


def _assert_retired(candidate: ACPRunnerClient) -> None:
    """A failed candidate must not retain a live process, readers, or RPCs."""
    transport = candidate._client
    assert transport._proc is None
    assert transport._reader_task is not None and transport._reader_task.done()
    assert transport._stderr_task is not None and transport._stderr_task.done()
    assert not transport._pending and not transport._writes and not transport._callback_tasks
    assert runner_client.get_existing_runner_client() is None


@pytest.mark.parametrize("action", ["reject", "exit", "cancel", "timeout"])
async def test_failed_handshake_reaps_peer_before_fresh_retry(runners: RunnerPair, action: str) -> None:
    """Retry must handshake with a new process even when the first is still responsive."""
    first, second = runners
    ready = asyncio.Event()

    async def started(_: ACPMessage) -> None:
        ready.set()

    first._client.set_notification_handler(started)
    if action == "timeout":
        first.config.startup_timeout_sec = 1
    pending = asyncio.create_task(runner_client.get_runner_client())
    await asyncio.wait_for(ready.wait(), 5)
    process = first._client._proc
    assert process is not None and process.returncode is None
    assert first._client._pending
    assert runner_client.get_existing_runner_client() is None
    if action == "cancel":
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    elif action == "timeout":
        with pytest.raises(TimeoutError):
            await pending
    else:
        await first._client.notify(action)
        if action == "reject":
            with pytest.raises(ACPResponseError, match="rejected initialize"):
                await pending
        else:
            with pytest.raises(ACPTransportError, match="connection closed"):
                await pending
    assert process.returncode is not None
    _assert_retired(first)
    assert await runner_client.get_runner_client() is second
    assert second.agent_capabilities == {"ready": True}


async def test_runner_exit_before_reading_initialize_allows_retry(runners: RunnerPair) -> None:
    """An immediate process exit cannot leave a cached runner or unresolved RPC."""
    first, second = runners
    first._client.args = ["-c", "raise SystemExit(2)"]
    with pytest.raises(ACPTransportError):
        await runner_client.get_runner_client()
    _assert_retired(first)
    assert await runner_client.get_runner_client() is second


async def test_cancel_during_failed_handshake_cleanup_still_reaps_child(runners: RunnerPair) -> None:
    """Cancellation while joining a callback must not strand the rejected process."""
    first, _ = runners
    started = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()

    async def blocked_callback(_: ACPMessage) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closing.set()
            await release.wait()

    first._client.set_notification_handler(blocked_callback)
    pending = asyncio.create_task(runner_client.get_runner_client())
    try:
        await asyncio.wait_for(started.wait(), 5)
        process = first._client._proc
        assert process is not None
        await first._client.notify("reject")
        await asyncio.wait_for(closing.wait(), 5)
        assert process.returncode is None
        pending.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert process.returncode is not None
    _assert_retired(first)


async def test_initial_callers_share_one_completed_handshake(runners: RunnerPair) -> None:
    """A disabled startup timer still requires a successful reply before publication."""
    first, second = runners
    ready = asyncio.Event()

    async def started(_: ACPMessage) -> None:
        ready.set()

    first._client.set_notification_handler(started)
    callers = [asyncio.create_task(runner_client.get_runner_client()) for _ in range(4)]
    await asyncio.wait_for(ready.wait(), 5)
    assert not any(task.done() for task in callers)
    assert runner_client.get_existing_runner_client() is None
    await first._client.notify("accept")
    assert await asyncio.gather(*callers) == [first] * len(callers)
    assert runner_client.get_existing_runner_client() is first
    assert first.agent_capabilities == {"ready": True}
    assert not first._client._pending and not second.is_running
