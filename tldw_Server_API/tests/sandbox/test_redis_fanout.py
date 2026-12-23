import asyncio
import os
import threading
import types
import uuid
from queue import Empty, Queue

import pytest


class _Bus:
    channels: dict[str, list["FakePubSub"]] = {}

    @classmethod
    def publish(cls, channel: str, data: bytes) -> None:
        subs = list(cls.channels.get(channel, []))
        for sub in subs:
            try:
                sub._q.put({"type": "message", "data": data})
            except Exception:
                continue


class FakePubSub:
    def __init__(self):
        self.closed = threading.Event()
        self._subs = set()
        self._q: Queue = Queue()

    def subscribe(self, channel: str) -> None:
        _Bus.channels.setdefault(channel, []).append(self)
        self._subs.add(channel)
        self._q.put({"type": "subscribe", "channel": channel})

    def close(self) -> None:
        for channel in self._subs:
            _Bus.channels[channel].remove(self)
        self.closed.set()
        self._q.put(None)

    def get_message(self, *, timeout: float):
        try:
            message = self._q.get(timeout=timeout)
        except Empty:
            return None
        if isinstance(message, Exception):
            raise message
        return message


class FakeRedis:
    def __init__(self):
        self.closed = threading.Event()
        self.subscriptions: list[FakePubSub] = []

    def close(self):
        self.closed.set()

    @classmethod
    def from_url(cls, url: str):
        return cls()

    def ping(self):

        return True

    def publish(self, channel: str, data: bytes):
        _Bus.publish(channel, data)

    def pubsub(self, ignore_subscribe_messages: bool = True):
        sub = FakePubSub()
        self.subscriptions.append(sub)
        return sub


async def _wait_until(predicate) -> None:
    """Wait for a listener transition rather than assuming a startup delay."""
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.005)


def test_redis_fanout_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("SANDBOX_WS_REDIS_FANOUT", raising=False)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")

    from tldw_Server_API.app.core.Sandbox import streams as sb_streams

    attempted = {"redis_client": False}

    def _raise_if_called(*args, **kwargs):
        attempted["redis_client"] = True
        raise AssertionError("create_sync_redis_client should not be called without SANDBOX_WS_REDIS_FANOUT")

    monkeypatch.setattr(sb_streams, "create_sync_redis_client", _raise_if_called)
    hub = sb_streams.RunStreamHub()

    assert attempted["redis_client"] is False
    assert hub.get_redis_status()["enabled"] is False


@pytest.mark.asyncio
async def test_redis_fanout_cross_worker(monkeypatch, request):
    # Enable fanout and use a unique channel
    chan = f"test:sandbox:{uuid.uuid4().hex}"
    monkeypatch.setenv("SANDBOX_WS_REDIS_FANOUT", "true")
    monkeypatch.setenv("SANDBOX_REDIS_URL", "redis://fake")
    monkeypatch.setenv("SANDBOX_WS_REDIS_CHANNEL", chan)

    # Inject fake redis module
    fake_mod = types.SimpleNamespace(Redis=FakeRedis)
    monkeypatch.setitem(__import__("sys").modules, "redis", fake_mod)

    # Import hub class after monkeypatch
    from tldw_Server_API.app.core.Sandbox.streams import RunStreamHub

    h1 = RunStreamHub()
    h2 = RunStreamHub()
    for hub in (h1, h2):
        request.addfinalizer(hub.stop_redis_fanout)
        hub.set_loop(asyncio.get_running_loop())
    await _wait_until(lambda: all(hub.get_redis_status()["connected"] for hub in (h1, h2)))
    run_id = "rid-redis-fanout"
    q = h2.subscribe_with_buffer(run_id)

    # Publish from hub1 and expect to receive on hub2 via Redis fanout
    h1.publish_stdout(run_id, b"hello", max_log_bytes=1024)

    frame = await asyncio.wait_for(q.get(), timeout=1.5)
    assert frame["type"] == "stdout"
    assert frame["encoding"] in {"utf8", "base64"}
    if frame["encoding"] == "utf8":
        assert frame["data"] == "hello"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_redis_fanout_cross_worker_real(monkeypatch, request):
    # Use a real Redis instance if available (SANDBOX_TEST_REDIS_URL or REDIS_URL or localhost)
    try:
        import redis  # type: ignore
    except Exception:
        pytest.skip("redis library not installed")
    url = os.getenv("SANDBOX_TEST_REDIS_URL") or os.getenv("REDIS_URL") or "redis://127.0.0.1:6379/0"
    try:
        client = redis.Redis.from_url(url)
        client.ping()
        client.close()
    except Exception:
        pytest.skip("Real Redis not available")

    chan = f"test:sandbox:{uuid.uuid4().hex}"
    monkeypatch.setenv("SANDBOX_WS_REDIS_FANOUT", "true")
    monkeypatch.setenv("SANDBOX_REDIS_URL", url)
    monkeypatch.setenv("SANDBOX_WS_REDIS_CHANNEL", chan)

    from tldw_Server_API.app.core.Sandbox.streams import RunStreamHub

    h1 = RunStreamHub()
    h2 = RunStreamHub()
    for hub in (h1, h2):
        request.addfinalizer(hub.stop_redis_fanout)
        hub.set_loop(asyncio.get_running_loop())
    await _wait_until(lambda: all(hub.get_redis_status()["connected"] for hub in (h1, h2)))
    run_id = f"rid-real-{uuid.uuid4().hex}"
    q = h2.subscribe_with_buffer(run_id)

    h1.publish_stdout(run_id, b"ping", max_log_bytes=1024)

    frame = await asyncio.wait_for(q.get(), timeout=3.0)
    assert frame["type"] == "stdout"
    assert frame["encoding"] in {"utf8", "base64"}
    if frame["encoding"] == "utf8":
        assert frame["data"] == "ping"


@pytest.mark.sandbox_no_reload
def test_health_includes_redis_ping(monkeypatch, request):

    # Setup app with sandbox routes and fake redis
    monkeypatch.setenv("TEST_MODE", "1")
    chan = f"test:sandbox:health:{uuid.uuid4().hex}"
    monkeypatch.setenv("SANDBOX_WS_REDIS_FANOUT", "true")
    monkeypatch.setenv("SANDBOX_REDIS_URL", "redis://fake")
    monkeypatch.setenv("SANDBOX_WS_REDIS_CHANNEL", chan)
    from tldw_Server_API.app.core.Sandbox import streams as sb_streams

    monkeypatch.setattr(sb_streams, "create_sync_redis_client", lambda **kwargs: FakeRedis())
    hub = sb_streams.RunStreamHub()
    request.addfinalizer(hub.stop_redis_fanout)
    monkeypatch.setattr(sb_streams, "_HUB", hub)

    import importlib

    if "tldw_Server_API.app.main" in importlib.sys.modules:
        importlib.reload(importlib.sys.modules["tldw_Server_API.app.main"])  # type: ignore[arg-type]
    main = importlib.import_module("tldw_Server_API.app.main")
    app = getattr(main, "app")
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        r = client.get("/api/v1/sandbox/health")
        assert r.status_code == 200
        data = r.json()
        assert "redis" in data
        assert data["redis"].get("enabled") is True
        assert data["redis"].get("connected") is True
        # Should include ping_ms when connected
        assert "ping_ms" in data["redis"]

    assert not hub.get_redis_status()["connected"]
    assert not _Bus.channels[chan]


@pytest.fixture
def synthetic_hub(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Start isolated hubs against a synthetic transport and stop their workers."""
    from tldw_Server_API.app.core.Sandbox import streams

    channel = f"test:sandbox:recovery:{uuid.uuid4().hex}"
    monkeypatch.setenv("SANDBOX_WS_REDIS_CHANNEL", channel)
    monkeypatch.setenv("SANDBOX_WS_REDIS_FANOUT", "true")
    monkeypatch.setenv("SANDBOX_REDIS_URL", "redis://fake")

    def create(client: FakeRedis) -> streams.RunStreamHub:
        monkeypatch.setattr(streams, "create_sync_redis_client", lambda **kwargs: client)
        hub = streams.RunStreamHub()
        hub.set_loop(asyncio.get_running_loop())
        request.addfinalizer(hub.stop_redis_fanout)
        return hub

    return create


@pytest.mark.asyncio
async def test_subscription_failure_and_listener_loss_recover_without_restart(synthetic_hub) -> None:
    class FailingPubSub(FakePubSub):
        def subscribe(self, channel: str) -> None:
            raise ConnectionError("subscribe failed")

    class FlakyRedis(FakeRedis):
        def pubsub(self, **kwargs):
            if not self.subscriptions:
                sub = FailingPubSub()
                self.subscriptions.append(sub)
                return sub
            return super().pubsub(**kwargs)

    source = synthetic_hub(FakeRedis())
    await _wait_until(lambda: source.get_redis_status()["connected"])
    client = FlakyRedis()
    receiver = synthetic_hub(client)
    queue = receiver.subscribe("run")
    await _wait_until(lambda: client.subscriptions and client.subscriptions[0].closed.is_set())
    assert receiver.get_redis_status()["enabled"]
    assert not receiver.get_redis_status()["connected"]
    receiver.publish_event("run", "local")
    assert (await asyncio.wait_for(queue.get(), 1))["event"] == "local"
    await _wait_until(lambda: receiver.get_redis_status()["connected"])
    client.subscriptions[1]._q.put(ConnectionError("lost subscription"))
    await _wait_until(lambda: client.subscriptions[1].closed.is_set())
    assert not receiver.get_redis_status()["connected"]
    await _wait_until(lambda: receiver.get_redis_status()["connected"])
    receiver.publish_event("run", "origin")
    source.publish_event("run", "remote")
    events = [(await asyncio.wait_for(queue.get(), 1))["event"] for _ in range(2)]
    assert events == ["origin", "remote"]
    assert queue.empty()
    receiver.stop_redis_fanout()
    assert all(sub.closed.is_set() for sub in client.subscriptions)
    assert client.closed.is_set()


@pytest.mark.asyncio
async def test_shutdown_interrupts_backoff(synthetic_hub) -> None:
    client = FakeRedis()
    hub = synthetic_hub(client)
    await _wait_until(lambda: hub.get_redis_status()["connected"])
    listener = hub._redis_thread
    client.subscriptions[0]._q.put(ConnectionError("disconnect"))
    await _wait_until(lambda: client.subscriptions[0].closed.is_set())
    hub.stop_redis_fanout()
    assert not listener.is_alive()
    assert not hub.get_redis_status()["connected"]
    assert len(client.subscriptions) == 1
    assert client.closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, ConnectionError("synthetic-private-detail")])
async def test_health_requires_positive_redis_ping(synthetic_hub, monkeypatch: pytest.MonkeyPatch, failure) -> None:
    from tldw_Server_API.app.api.v1.endpoints import sandbox
    from tldw_Server_API.app.core.Sandbox import streams

    class FailedProbe(FakeRedis):
        def ping(self):
            if isinstance(failure, Exception):
                raise failure
            return failure

    hub = synthetic_hub(FailedProbe())
    monkeypatch.setattr(streams, "_HUB", hub)
    await _wait_until(lambda: hub.get_redis_status()["connected"])
    for health in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        result = await health()
        assert result["ok"] is False
        assert result["redis"]["connected"] is True
        assert result["redis"]["ping_ok"] is False
        assert "synthetic-private-detail" not in str(result)


@pytest.mark.asyncio
async def test_listener_requires_subscription_ack_and_accepts_binary_channel(
    synthetic_hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import sandbox
    from tldw_Server_API.app.core.Sandbox import streams

    class DelayedSubscription(FakePubSub):
        def subscribe(self, channel: str) -> None:
            self.channel = channel

    class BinaryRedis(FakeRedis):
        def pubsub(self, **kwargs):
            sub = DelayedSubscription()
            self.subscriptions.append(sub)
            return sub

    client = BinaryRedis()
    hub = synthetic_hub(client)
    monkeypatch.setattr(streams, "_HUB", hub)
    await _wait_until(lambda: client.subscriptions and hasattr(client.subscriptions[0], "channel"))
    assert hub.ping_redis()["ok"]
    for health in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        result = await health()
        assert result["ok"] is False
        assert result["redis"]["connected"] is False
    sub = client.subscriptions[0]
    sub._q.put({"type": "subscribe", "channel": sub.channel.encode("utf-8")})
    await _wait_until(lambda: hub.get_redis_status()["connected"])


@pytest.mark.asyncio
async def test_redis_outage_at_startup_and_clean_restart(monkeypatch, request) -> None:
    from tldw_Server_API.app.core.Sandbox import streams

    clients: list[FakeRedis] = []
    attempts = 0

    def connect(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("initial connection unavailable")
        clients.append(FakeRedis())
        return clients[-1]

    monkeypatch.setenv("SANDBOX_WS_REDIS_FANOUT", "true")
    monkeypatch.setenv("SANDBOX_WS_REDIS_CHANNEL", f"test:sandbox:restart:{uuid.uuid4().hex}")
    monkeypatch.setattr(streams, "create_sync_redis_client", connect)
    hub = streams.RunStreamHub()
    request.addfinalizer(hub.stop_redis_fanout)
    hub.start_redis_fanout()
    await _wait_until(lambda: hub.get_redis_status()["connected"])
    hub.stop_redis_fanout()
    assert clients[0].closed.is_set()
    hub.start_redis_fanout()
    await _wait_until(lambda: hub.get_redis_status()["connected"])
    assert attempts == 3


@pytest.mark.asyncio
async def test_application_shutdown_closes_enabled_listener(synthetic_hub, monkeypatch: pytest.MonkeyPatch) -> None:
    """Normal lifespan teardown releases both the active subscription and its client."""
    from tldw_Server_API.app.api.v1.endpoints import sandbox
    from tldw_Server_API.app.core.Sandbox import default_service, streams

    client = FakeRedis()
    hub = synthetic_hub(client)
    monkeypatch.setattr(streams, "_HUB", hub)
    monkeypatch.setattr(default_service.sandbox_service, "shutdown", lambda: None)
    await _wait_until(lambda: hub.get_redis_status()["connected"])
    await sandbox._sandbox_shutdown()
    assert not hub.get_redis_status()["connected"]
    assert client.subscriptions[0].closed.is_set()
    assert client.closed.is_set()


def test_listener_without_a_client_reports_a_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Sandbox.streams import RunStreamHub

    monkeypatch.setenv("SANDBOX_WS_REDIS_FANOUT", "false")
    hub = RunStreamHub()
    with pytest.raises(ConnectionError):
        hub._listen_to_subscription()
