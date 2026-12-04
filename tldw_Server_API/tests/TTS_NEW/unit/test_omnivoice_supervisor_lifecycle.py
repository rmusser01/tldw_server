"""Exercise the adapter, authenticated transport and process lifetime together."""

import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from tldw_Server_API.app.core.TTS.adapters import omnivoice_sidecar_supervisor as supervisor_module
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter import OmniVoiceAdapter
from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_protocol import X_TLDW_SIDECAR_TOKEN_HEADER
from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_supervisor import OmniVoiceSidecarSupervisor
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSGenerationError
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2
from tldw_Server_API.tests.TTS_NEW.unit.test_omnivoice_sidecar_supervisor import _FakeProcess

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class Sidecar:
    """Only the operating-system child and HTTP peer are simulated."""

    def __init__(self, monkeypatch, tmp_path, idle):
        self.supervisor = OmniVoiceSidecarSupervisor(
            {
                "extra_params": {
                    "idle_shutdown_seconds": idle,
                    "healthcheck_timeout_seconds": 1,
                    "healthcheck_interval_seconds": 0.01,
                }
            },
            repo_root=tmp_path,
        )
        self.adapter = OmniVoiceAdapter({"_supervisor": self.supervisor})
        self.service = TTSServiceV2()
        self.service._omnivoice_supervisor = self.supervisor
        self.spawned, self.health_started, self.first_started, self.stopped = (asyncio.Event() for _ in range(4))
        self.spawn_gate, self.health_gate, self.first_gate = (asyncio.Event() for _ in range(3))
        for gate in (self.spawn_gate, self.health_gate, self.first_gate):
            gate.set()
        self.children = []
        self.ready = []
        self.posts = []
        self.clients = []
        monkeypatch.setattr(supervisor_module, "is_port_free", lambda *_: True)
        monkeypatch.setattr(supervisor_module.asyncio, "create_subprocess_exec", self.spawn)
        monkeypatch.setattr(supervisor_module, "create_sidecar_async_client", self.client)

    async def spawn(self, *_, env, **kwargs):
        child = _FakeProcess()
        child.token = env["OMNIVOICE_SIDECAR_TOKEN"]
        terminate = child.terminate

        def stop():
            terminate()
            self.stopped.set()

        child.terminate = Mock(side_effect=stop)
        self.children.append(child)
        self.spawned.set()
        await self.spawn_gate.wait()
        return child

    def client(self, *, timeout=None):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.respond), timeout=timeout)
        self.clients.append(client)
        return client

    async def respond(self, request):
        child = self.children[-1]
        if request.headers.get(X_TLDW_SIDECAR_TOKEN_HEADER) != child.token:
            return httpx.Response(401)
        if request.url.path == "/health":
            self.health_started.set()
            await self.health_gate.wait()
            if child.returncode is not None:
                raise httpx.ConnectError("test child already exited", request=request)
            self.ready.append(child)
            return httpx.Response(200, json={"ready": True})
        if request.url.path != "/v1/synthesize":
            return httpx.Response(404)
        self.posts.append(child)
        if child not in self.ready:
            return httpx.Response(503)
        text = json.loads(request.content)["text"]
        if text == "fail":
            return httpx.Response(500)
        if text == "first":
            self.first_started.set()
            await self.first_gate.wait()
        if child.returncode is not None:
            raise httpx.ReadError("test child stopped during synthesis", request=request)
        return httpx.Response(200, content=b"\x00\x01", headers={"X-OmniVoice-Audio-Format": "pcm"})

    def generate(self, text="next"):
        request = TTSRequest(text=text, voice="auto", format=AudioFormat.PCM, stream=False)
        return asyncio.create_task(self.adapter.generate(request))


@pytest.fixture
async def sidecar(monkeypatch, tmp_path, request):
    fixture = Sidecar(monkeypatch, tmp_path, getattr(request, "param", 0))
    try:
        yield fixture
    finally:
        for gate in (fixture.spawn_gate, fixture.health_gate, fixture.first_gate):
            gate.set()
        await fixture.service.shutdown()


async def test_cancelled_cold_waiter_never_admits_synthesis_before_authenticated_readiness(sidecar):
    sidecar.health_gate.clear()
    first = sidecar.generate()
    await asyncio.wait_for(sidecar.health_started.wait(), 2)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, 2)
    successor = sidecar.generate()
    try:
        done, _ = await asyncio.wait({successor}, timeout=0.04)
        early_posts = len(sidecar.posts)
    finally:
        sidecar.health_gate.set()
        results = await asyncio.gather(successor, return_exceptions=True)
    assert not done and early_posts == 0  # nosec B101
    assert results[0].audio_data == b"\x00\x01"  # nosec B101


async def test_overlapping_healthy_cold_requests_share_one_ready_child(sidecar):
    sidecar.health_gate.clear()
    requests = [sidecar.generate() for _ in range(2)]
    await asyncio.wait_for(sidecar.health_started.wait(), 2)
    sidecar.health_gate.set()
    assert all(result.audio_data for result in await asyncio.gather(*requests))  # nosec B101
    assert len(sidecar.children) == 1 and sidecar.ready == sidecar.children  # nosec B101
    assert sidecar.posts == sidecar.children * 2  # nosec B101


@pytest.mark.parametrize("sidecar", [0.04], indirect=True)
async def test_completed_synthesis_retires_without_another_request(sidecar):
    assert (await sidecar.generate()).audio_data  # nosec B101
    await asyncio.wait_for(sidecar.stopped.wait(), 0.8)
    assert sidecar.children[0].returncode is not None  # nosec B101
    assert (await sidecar.generate()).audio_data  # nosec B101
    assert len(sidecar.children) == 2  # nosec B101
    await sidecar.service.shutdown()
    for child in sidecar.children:
        child.terminate.assert_called_once()
    assert all(client.is_closed for client in sidecar.clients)  # nosec B101


@pytest.mark.parametrize("sidecar", [0.04, 0], ids=["retire", "stay-resident"], indirect=True)
async def test_last_active_synthesis_owns_idle_interval(sidecar):
    sidecar.first_gate.clear()
    first = sidecar.generate("first")
    try:
        await asyncio.wait_for(sidecar.first_started.wait(), 2)
        await asyncio.sleep(0.10)
        second = await sidecar.generate()
        await asyncio.sleep(0.10)
        prematurely_stopped = sidecar.stopped.is_set()
    finally:
        sidecar.first_gate.set()
        (first_result,) = await asyncio.gather(first, return_exceptions=True)
    assert not prematurely_stopped and len(sidecar.children) == 1  # nosec B101
    assert first_result.audio_data == second.audio_data == b"\x00\x01"  # nosec B101
    if sidecar.supervisor._idle_shutdown_seconds:
        await asyncio.wait_for(sidecar.stopped.wait(), 0.8)
    else:
        await asyncio.sleep(0.10)
        assert not sidecar.stopped.is_set()  # nosec B101
    await sidecar.service.shutdown()
    await sidecar.supervisor.shutdown()
    sidecar.children[0].terminate.assert_called_once()


@pytest.mark.parametrize("phase", ["creating-process", "waiting-for-health"])
async def test_service_shutdown_owns_cold_process_before_and_after_spawn(sidecar, phase):
    before_handle = phase == "creating-process"
    gate = sidecar.spawn_gate if before_handle else sidecar.health_gate
    gate.clear()
    caller = sidecar.generate()
    await asyncio.wait_for((sidecar.spawned if before_handle else sidecar.health_started).wait(), 2)
    closing = asyncio.create_task(sidecar.service.shutdown())
    await asyncio.sleep(0)
    caller.cancel()
    (cancelled,) = await asyncio.gather(caller, return_exceptions=True)
    try:
        if not before_handle:
            await asyncio.wait_for(asyncio.shield(closing), 0.5)
    finally:
        gate.set()
        await asyncio.wait_for(closing, 2)
    assert isinstance(cancelled, asyncio.CancelledError)  # nosec B101
    assert sidecar.posts == []  # nosec B101
    sidecar.children[0].terminate.assert_called_once()
    assert sidecar.supervisor.port is None  # nosec B101
    assert all(client.is_closed for client in sidecar.clients)  # nosec B101
    with pytest.raises(RuntimeError, match="closing"):
        await sidecar.supervisor.ensure_started()


async def test_child_exit_after_cold_waiter_cancels_is_reaped_and_backed_off(sidecar):
    sidecar.health_gate.clear()
    caller = sidecar.generate()
    await asyncio.wait_for(sidecar.health_started.wait(), 2)
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)
    sidecar.children[0].returncode = 19
    successor = sidecar.generate()
    sidecar.health_gate.set()
    with pytest.raises(RuntimeError, match="health|backing off"):
        await asyncio.wait_for(successor, 2)
    with pytest.raises(RuntimeError, match="backing off"):
        await sidecar.supervisor.ensure_started()
    assert sidecar.supervisor.port is None and sidecar.posts == []  # nosec B101


async def test_child_exits_between_ready_notification_and_waiter_resuming(sidecar):
    sidecar.health_gate.clear()
    caller = sidecar.generate()
    await asyncio.wait_for(sidecar.health_started.wait(), 2)
    sidecar.supervisor._startup.add_done_callback(lambda _: setattr(sidecar.children[0], "returncode", 19))
    sidecar.health_gate.set()
    with pytest.raises(RuntimeError, match="no longer ready"):
        await caller
    assert sidecar.supervisor.port is None and sidecar.posts == []  # nosec B101


@pytest.mark.parametrize("sidecar", [0.04], indirect=True)
async def test_abandoned_cold_start_retires_without_a_successor(sidecar):
    sidecar.health_gate.clear()
    caller = sidecar.generate()
    await asyncio.wait_for(sidecar.health_started.wait(), 2)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    sidecar.health_gate.set()
    await asyncio.wait_for(sidecar.stopped.wait(), 0.8)
    assert sidecar.posts == []  # nosec B101
    sidecar.children[0].terminate.assert_called_once()


@pytest.mark.parametrize("sidecar", [0.04], indirect=True)
async def test_idle_retirement_clears_the_address_of_an_already_exited_child(sidecar):
    await sidecar.generate()
    sidecar.children[0].returncode = 19
    await asyncio.sleep(0.10)
    assert sidecar.supervisor.port is None  # nosec B101
    sidecar.children[0].terminate.assert_not_called()
    assert (await sidecar.generate()).audio_data  # nosec B101
    assert len(sidecar.children) == 2  # nosec B101


async def test_service_shutdown_stops_pending_health_without_a_caller_cancellation(sidecar):
    sidecar.health_gate.clear()
    caller = sidecar.generate()
    await asyncio.wait_for(sidecar.health_started.wait(), 2)
    shutdown = asyncio.create_task(sidecar.service.shutdown())
    try:
        completed, _ = await asyncio.wait({shutdown}, timeout=0.2)
    finally:
        sidecar.health_gate.set()
        result, _ = await asyncio.gather(caller, shutdown, return_exceptions=True)
    assert completed and isinstance(result, RuntimeError)  # nosec B101
    assert sidecar.posts == [] and sidecar.supervisor.port is None  # nosec B101
    sidecar.children[0].terminate.assert_called_once()


@pytest.mark.parametrize("sidecar", [0.04], indirect=True)
@pytest.mark.parametrize("ending", ["cancel", "failed"])
async def test_new_work_renews_previous_idle_timer_and_releases_on_exit(sidecar, ending):
    assert (await sidecar.generate()).audio_data  # nosec B101
    sidecar.first_gate.clear()
    first = sidecar.generate("first")
    try:
        await asyncio.wait_for(sidecar.first_started.wait(), 2)
        await asyncio.sleep(0.10)
        assert not sidecar.stopped.is_set()  # nosec B101
        if ending == "cancel":
            first.cancel()
        else:
            with pytest.raises(TTSGenerationError):
                await sidecar.generate("fail")
    finally:
        sidecar.first_gate.set()
        (outcome,) = await asyncio.gather(first, return_exceptions=True)
    assert isinstance(outcome, asyncio.CancelledError) == (ending == "cancel")  # nosec B101
    await asyncio.wait_for(sidecar.stopped.wait(), 0.8)
    assert len(sidecar.children) == 1  # nosec B101
