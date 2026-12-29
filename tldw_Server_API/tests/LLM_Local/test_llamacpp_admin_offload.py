"""ASGI regressions for llama.cpp administration under a contended configuration lock."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from tldw_Server_API.app.api.v1.endpoints import llamacpp as api
from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError
from tldw_Server_API.app.core.Local_LLM import llamacpp_config_service as config
from tldw_Server_API.app.core.Local_LLM import llamacpp_inventory_service as inventory
from tldw_Server_API.app.core.Local_LLM import llamacpp_provider_service as provider
from tldw_Server_API.tests.LLM_Local.test_llamacpp_provider_and_logs_api import _Handler, _make_app, _Manager

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]

CHAT = ("legacy", "default", "selected")
BASE = "/api/v1/llamacpp"


async def write(target: str, state: str = "running") -> httpx.Response:
    owner = asyncio.get_running_loop()
    manager = _Manager(_Handler(status=state if target == "legacy" else "running", port=8181))

    def get_runtime(profile_id: str):
        assert asyncio.get_running_loop() is owner
        assert profile_id == (api.DEFAULT_PROFILE_ID if target == "default" else "one")
        if state == "missing":
            raise api.LlamaCppProfileNotFoundError("No such profile")
        return api.LlamaCppRuntime(profile_id=profile_id, state=state, host="127.0.0.1", port=8181)

    if target in ("default", "selected"):
        manager.llamacpp_supervisor = SimpleNamespace(get_runtime=get_runtime)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_make_app(manager)), base_url="http://testserver"
    ) as client:
        if target == "config":
            return await client.put(BASE + "/config", json={"default_port": 8181})
        prefix = "/profiles/one" if target == "selected" else ""
        return await client.post(BASE + prefix + "/use-in-chat")


@pytest.mark.parametrize("target", ["config", *CHAT])
async def test_heartbeat_runs_while_another_thread_holds_the_config_lock(target, monkeypatch):
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    lock = threading.Lock()
    held = threading.Event()
    attempted = threading.Event()
    release = threading.Event()
    timed_out = threading.Event()
    events = []

    def holder():
        with lock:
            held.set()
            if not attempted.wait(10) or not release.wait(2):
                timed_out.set()

    def heartbeat():
        events.append(("heartbeat", threading.get_ident()))
        release.set()

    @contextmanager
    def contended_lock():
        # Only the event loop can release the holder before the safety timeout.
        attempted.set()
        loop.call_soon_threadsafe(heartbeat)
        with lock:
            events.append(("locked", threading.get_ident()))
            yield
            events.append(("unlocked", threading.get_ident()))

    service = config if target == "config" else provider
    monkeypatch.setattr(service, "llamacpp_config_write_lock", contended_lock)
    monkeypatch.setattr(
        service.setup_manager, "update_config", lambda data: events.append((data, threading.get_ident()))
    )
    monkeypatch.setattr(service, "refresh_config_cache", lambda: events.append(("refresh", threading.get_ident())))
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: None)
    monkeypatch.setattr(provider, "get_provider_endpoint_env_override", lambda: "EXAMPLE_OVERRIDE")
    monkeypatch.delenv("LLAMACPP_PORT", raising=False)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert await asyncio.to_thread(held.wait, 5)
        response = await write(target)
    finally:
        attempted.set()
        release.set()
        await asyncio.to_thread(thread.join, 5)
    assert not timed_out.is_set(), "event loop stalled behind the config lock"
    assert response.status_code == 200, response.text
    endpoint = "http://127.0.0.1:8181"
    update = {"LlamaCpp": {"default_port": 8181}} if target == "config" else {"Local-API": {"llama_api_IP": endpoint}}
    worker = events[1][1]
    assert worker != loop_thread
    assert events == [
        ("heartbeat", loop_thread),
        ("locked", worker),
        (update, worker),
        ("refresh", worker),
        ("unlocked", worker),
    ]
    if target != "config":
        assert response.json() == {
            "provider": "llama",
            "endpoint": endpoint,
            "updated": True,
            "effective": False,
            "warnings": ["EXAMPLE_OVERRIDE is set, so updating Local-API.llama_api_IP may not affect chat."],
        }


@pytest.mark.parametrize("target", ["config", *CHAT])
@pytest.mark.parametrize("failure", ["lock", "write", "refresh"])
async def test_write_failures_are_sanitized(target, failure, monkeypatch):
    service = config if target == "config" else provider
    lock = Mock(return_value=threading.Lock())
    update = Mock()
    refresh = Mock()
    if failure == "lock":
        lock.side_effect = LockAcquisitionError("private lock path")
    else:
        (update if failure == "write" else refresh).side_effect = OSError("private path")
    monkeypatch.delenv("LLAMACPP_PORT", raising=False)
    monkeypatch.setattr(service, "llamacpp_config_write_lock", lock)
    monkeypatch.setattr(service.setup_manager, "update_config", update)
    monkeypatch.setattr(service, "refresh_config_cache", refresh)
    response = await write(target)
    assert response.status_code == 500
    subject = "configuration" if target == "config" else "chat provider endpoint"
    assert response.json() == {"detail": f"Failed to update llama.cpp {subject}."}
    assert update.call_count == int(failure != "lock")
    assert refresh.call_count == int(failure == "refresh")


@pytest.mark.parametrize(
    "target,state,status",
    [
        *[(target, "stopped", 409) for target in CHAT],
        ("default", "missing", 409),
        ("selected", "missing", 404),
    ],
)
async def test_unavailable_owner_does_not_write_or_fall_back(target, state, status, monkeypatch):
    lock = Mock(side_effect=AssertionError("unexpected provider write"))
    monkeypatch.setattr(provider, "llamacpp_config_write_lock", lock)
    response = await write(target, state)
    assert response.status_code == status, response.text
    expected = "no such profile" if status == 404 else "not running"
    assert expected in response.json()["detail"].lower()
    lock.assert_not_called()


@pytest.mark.parametrize("path", ["/config", "/inventory", "/models/register-path"])
async def test_configuration_and_legacy_inventory_io_runs_in_workers(path, monkeypatch):
    owner = threading.get_ident()
    calls = []

    def load():
        calls.append(("config", threading.get_ident()))
        return None

    def scan(state):
        calls.append(("scan", threading.get_ident()))
        return {"models": []}

    def register(model_path):
        calls.append(("register", threading.get_ident()))
        raise api.ServerError("Invalid model path")

    monkeypatch.setattr(config, "load_comprehensive_config", load)
    monkeypatch.setattr(inventory, "scan_inventory", scan)
    monkeypatch.setattr(inventory, "register_model_path", register)
    app = _make_app(_Manager(_Handler()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        if path == "/models/register-path":
            response = await client.post(BASE + path, json={"path": "/models/file.gguf"})
            assert response.status_code == 400 and response.json()["detail"] == "Invalid model path"
            expected = ["register"]
        else:
            response = await client.get(BASE + path)
            assert response.status_code == 200, response.text
            expected = ["config", "scan"] if path == "/inventory" else ["config"]
    assert [name for name, _ in calls] == expected
    assert all(thread != owner for _, thread in calls)


async def test_legacy_service_surfaces_the_lock_failure_as_a_provider_write_error(monkeypatch):
    failure = LockAcquisitionError("private lock path")
    monkeypatch.setattr(provider, "llamacpp_config_write_lock", Mock(side_effect=failure))
    with pytest.raises(provider.ProviderConfigWriteError) as raised:
        await provider.use_managed_server_in_chat(_Manager(_Handler()))
    assert raised.value.__cause__ is failure
