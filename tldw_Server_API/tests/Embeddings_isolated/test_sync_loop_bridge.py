"""TASK-13950.222 part 3a: synchronous code reaches the async embeddings runtime through one shared loop thread.

The runtime's connection pools are per event loop, exit cleanup closes only a live loop's clients, and the bridge
(``core/Embeddings/sync_loop_thread.py``) runs ``create_embeddings_batch_async`` for the blocking functions. Nothing
here reaches a provider: the runtime function, an adapter, the engine or ``http_client.fetch`` is stubbed.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import importlib
import os
import subprocess  # nosec B404  # fixed argv, no shell
import sys
import textwrap
import threading
import time
import uuid
import weakref
from collections.abc import Callable
from functools import cache
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from loguru import logger

import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
from tldw_Server_API.app.core.Embeddings import provider_runtime as rt
from tldw_Server_API.tests.Embeddings_isolated.test_provider_resolution import EMBEDDING_CALL_TARGET_GOLDEN
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIED_MODEL,
    MODEL,
    POLICY_CASES,
    UNREADABLE_STORE,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    issue,
    set_provider_override,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("local_hf_tokenizer_lookups")]

ST_MODULE = "tldw_Server_API.app.core.Embeddings.sync_loop_thread"
THREAD = "embeddings-sync-loop"
REFUSED_METRIC = "embeddings_sync_bridge_refused_total"
HF_MODEL = "sentence-transformers/bridge-test"
VECTOR = [0.25, 0.5]


def _loop_thread() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, name="test-app-loop", daemon=True)
    thread.start()
    return loop, thread


def _stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def _on(loop: asyncio.AbstractEventLoop, coro: Any) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, loop).result(5)


class _Client:
    """A pooled client that records the loop it was made on and the loop that closed it."""

    def __init__(self, **_kwargs: Any) -> None:
        self.created_on = asyncio.get_running_loop()
        self.closed_on: asyncio.AbstractEventLoop | None = None
        self.is_closed = False

    async def aclose(self) -> None:
        self.closed_on = asyncio.get_running_loop()
        self.is_closed = True


# ---- per-loop pools and exit cleanup (design points 1 and 5) ------------------------------------


def test_pools_are_per_loop(monkeypatch):
    monkeypatch.setattr(rt, "_create_async_client", _Client)
    manager = rt.ConnectionPoolManager()
    loop_a, thread_a = _loop_thread()
    loop_b, thread_b = _loop_thread()
    try:
        client_a = _on(loop_a, manager.get_session("openai"))
        client_b = _on(loop_b, manager.get_session("openai"))
        assert client_a is not client_b
        assert (client_a.created_on, client_b.created_on) == (loop_a, loop_b)
        assert _on(loop_a, manager.get_session("openai")) is client_a

        _on(loop_b, manager.close_all())
        assert client_b.closed_on is loop_b
        assert client_a.closed_on is None
        assert _on(loop_a, manager.get_session("openai")) is client_a
    finally:
        _stop_loop(loop_a, thread_a)
        _stop_loop(loop_b, thread_b)


def test_a_closed_loops_pools_are_dropped_by_the_next_loop(monkeypatch):
    # The stub client keeps its loop, as an httpx client's keep-alive transport does: the value pins its weak key.
    monkeypatch.setattr(rt, "_create_async_client", _Client)
    manager = rt.ConnectionPoolManager()

    async def session_on_this_loop() -> weakref.ref:
        await manager.get_session("openai")
        return weakref.ref(asyncio.get_running_loop())

    closed_loop = asyncio.run(session_on_this_loop())  # asyncio.run closes the loop, not its clients
    asyncio.run(session_on_this_loop())

    assert closed_loop() not in manager.registered_loops()
    gc.collect()
    assert closed_loop() is None


def test_cleanup_on_exit_never_closes_a_client_from_another_loop(monkeypatch):
    async def _no_cache_task() -> None:
        return None

    monkeypatch.setattr(rt, "_create_async_client", _Client)
    manager = rt.ConnectionPoolManager()
    monkeypatch.setattr(rt, "connection_manager", manager)
    monkeypatch.setattr(rt.embedding_cache, "stop_cleanup_task", _no_cache_task)
    loop, thread = _loop_thread()
    client = _on(loop, manager.get_session("openai"))
    _stop_loop(loop, thread)

    rt.cleanup_on_exit()

    assert client.closed_on is None
    assert loop not in getattr(manager, "_loops", {loop: "the single pool dict"})  # dropped, not kept for later


# ---- shared helpers for the bridge ---------------------------------------------------------------


@pytest.fixture
def st():
    return importlib.import_module(ST_MODULE)


@pytest.fixture(autouse=True)
def _no_bridge_thread_left():
    yield
    module = sys.modules.get(ST_MODULE)
    if module is not None:
        module.reset_for_tests()
    assert _bridge_threads() == []


def _bridge_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == THREAD and t.is_alive()]


def _runtime_stub(monkeypatch, behaviour: Callable[..., Any] | None = None) -> list[dict[str, Any]]:
    """Replace the runtime batch function; each call is recorded, then ``behaviour`` (if any) answers it."""
    calls: list[dict[str, Any]] = []

    async def create_embeddings_batch_async(texts, provider, model_id=None, dimensions=None, **kwargs):
        calls.append(
            {
                "texts": texts,
                "provider": provider,
                "model_id": model_id,
                "loop": asyncio.get_running_loop(),
                "thread": threading.current_thread().name,
                **kwargs,
            }
        )
        if behaviour is not None:
            return await behaviour(texts, provider, model_id, dimensions, **kwargs)
        return [list(VECTOR) for _ in texts]

    monkeypatch.setattr(rt, "create_embeddings_batch_async", create_embeddings_batch_async)
    return calls


def _adapter_stub(monkeypatch, behaviour: Callable[[dict], Any] | None = None) -> list[dict[str, Any]]:
    """Replace the adapter registry: every provider's ``aembed`` records its request and returns ``VECTOR`` rows."""
    requests: list[dict[str, Any]] = []

    async def aembed(request):
        requests.append(request)
        if behaviour is not None:
            await behaviour(request)
        return {"data": [{"index": i, "embedding": list(VECTOR)} for i, _ in enumerate(request["input"])]}

    registry = SimpleNamespace(get_adapter=lambda _name: SimpleNamespace(aembed=aembed))
    monkeypatch.setattr(rt._embeddings_adapter_registry, "get_embeddings_registry", lambda: registry)
    return requests


def _blocking(**kwargs: Any) -> list[list[float]]:
    return rt.create_embeddings_batch_blocking(["hello"], "huggingface", HF_MODEL, **kwargs)


def _caught(fn: Callable[[], Any]) -> Callable[[], None]:
    """Run ``fn`` in a thread body; keep its result or exception and when it ended."""
    box: dict[str, Any] = {}

    def body() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - the test inspects whatever the call raised
            box["value"] = exc
        box["ended"] = time.monotonic()

    body.box = box
    return body


def _wait_for_pending(bridge, count: int, budget: float = 5.0) -> None:
    """Wait until ``count`` calls are submitted to ``bridge``; fail loudly if they never are."""
    deadline = time.monotonic() + budget
    while len(bridge.futures) < count:
        assert time.monotonic() < deadline, f"only {len(bridge.futures)} of {count} calls reached the bridge"
        time.sleep(0.005)


def _refused(code: str) -> float:
    from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

    return get_metrics_registry().get_cumulative_counter(REFUSED_METRIC, {"code": code})


@contextlib.contextmanager
def _error_records():
    records: list[dict[str, Any]] = []
    handler = logger.add(lambda message: records.append(message.record), level="ERROR")
    try:
        yield records
    finally:
        logger.remove(handler)


def _assert_shutdown(value: Any, st_module) -> None:
    assert isinstance(value, st_module.EmbeddingsBridgeError), value
    assert (value.code, value.retryable) == ("shutdown", True)


# ---- B1 + I7: lifecycle and shutdown ---------------------------------------------------------------


@pytest.fixture(scope="module")
def full_app_factory():
    from tldw_Server_API.tests.helpers.app_main_state import reload_app_main

    # Build the full app once; each test still runs its real startup and shutdown.
    return cache(reload_app_main)


@contextlib.contextmanager
def _full_app(tmp_path, monkeypatch, factory):
    from fastapi.testclient import TestClient

    from tldw_Server_API.tests.helpers.app_main_state import app_main_isolated, set_app_main

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:////{(tmp_path / 'auth_users.db').resolve()}")
    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    with app_main_isolated():
        fastapi_app = set_app_main(factory()).app
        with TestClient(fastapi_app) as client:
            yield client


def test_router_lifespan_exit_stops_the_bridge_without_latching(st, monkeypatch, tmp_path, full_app_factory):
    _runtime_stub(monkeypatch)
    with _full_app(tmp_path, monkeypatch, full_app_factory):
        assert _blocking() == [VECTOR]
        old = st._state.bridge
        assert old.thread.is_alive()

    assert not old.thread.is_alive()
    assert st._state.closed is False
    assert _blocking() == [VECTOR]  # a stopped (or dead) bridge is rebuilt by the next call
    assert st._state.bridge is not old and st._state.bridge.thread.is_alive()


def test_a_later_bridge_call_after_a_lifespan_restart_succeeds(st, monkeypatch, tmp_path, full_app_factory):
    _runtime_stub(monkeypatch)
    for _ in range(2):
        with _full_app(tmp_path, monkeypatch, full_app_factory):
            pass
        assert _blocking() == [VECTOR]


def test_atexit_latch_refuses_and_starts_no_thread(st, monkeypatch):
    _runtime_stub(monkeypatch)
    assert _blocking() == [VECTOR]

    st.shutdown()  # the registered atexit handler
    assert _bridge_threads() == []
    started = time.monotonic()
    with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        _blocking()
    assert time.monotonic() - started < 1
    _assert_shutdown(exc_info.value, st)
    assert _bridge_threads() == []

    st.reset_for_tests()
    assert _blocking() == [VECTOR]


def test_shutdown_error_is_retryable_for_recipe_runs(st, monkeypatch):
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _classify_recipe_run_job_error

    _runtime_stub(monkeypatch)
    st.shutdown()
    with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        _blocking()

    assert _classify_recipe_run_job_error(exc_info.value).retryable is True
    assert _classify_recipe_run_job_error(st.EmbeddingsBridgeError("shutdown")).retryable is True


def test_a_submit_racing_a_stop_fails_fast_with_a_retryable_shutdown(st, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    async def wedge(*_args, **_kwargs):
        entered.set()
        release.wait(10)  # blocks the bridge loop thread itself, as a misbehaving sync call on the loop would
        return [list(VECTOR)]

    _runtime_stub(monkeypatch, wedge)
    in_flight, racing = _caught(_blocking), _caught(_blocking)
    threading.Thread(target=in_flight, daemon=True).start()
    assert entered.wait(5)
    bridge = st._state.bridge
    threading.Thread(target=racing, daemon=True).start()
    _wait_for_pending(bridge, 2)  # the racing call is submitted, queued behind the wedged one
    stopper = threading.Thread(target=st.stop, kwargs={"timeout": 0.2}, daemon=True)
    try:
        stop_started = time.monotonic()
        stopper.start()
        deadline = time.monotonic() + 3
        while not bridge.stopping and time.monotonic() < deadline:
            time.sleep(0.005)
        # A submit that follows the stop on this bridge fails at once.
        with pytest.raises(st.EmbeddingsBridgeError) as late:
            bridge.submit((["x"], "huggingface", HF_MODEL, None), {})
        _assert_shutdown(late.value, st)
        for body in (in_flight, racing):
            deadline = time.monotonic() + 3
            while "ended" not in body.box and time.monotonic() < deadline:
                time.sleep(0.01)
            _assert_shutdown(body.box.get("value"), st)
            assert body.box["ended"] - stop_started < 1  # never the 300 s deadline
    finally:
        release.set()
        stopper.join(10)
        bridge.thread.join(10)


def test_a_wedged_stop_takes_one_timeout_and_releases_callers_before_the_join(st, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    async def wedge(*_args, **_kwargs):
        entered.set()
        release.wait(10)  # blocks the bridge loop thread, so the cleanup never runs in time
        return [list(VECTOR)]

    _runtime_stub(monkeypatch)
    assert _blocking() == [VECTOR]  # warm: bridge start-up does not count against the bound
    _runtime_stub(monkeypatch, wedge)
    in_flight = _caught(_blocking)
    threading.Thread(target=in_flight, daemon=True).start()
    assert entered.wait(5)
    bridge = st._state.bridge
    real_join = bridge.thread.join
    pending_at_join: list[int] = []

    def join(timeout=None):
        pending_at_join.append(len(bridge.futures))
        return real_join(timeout)

    monkeypatch.setattr(bridge.thread, "join", join)
    try:
        started = time.monotonic()
        st.stop(timeout=0.4)
        took = time.monotonic() - started

        assert took < 0.6  # one timeout covers the cleanup wait and the join, never two
        assert pending_at_join == [0]  # callers were released before the join
        deadline = time.monotonic() + 3
        while "ended" not in in_flight.box and time.monotonic() < deadline:
            time.sleep(0.01)
        _assert_shutdown(in_flight.box.get("value"), st)
    finally:
        release.set()
        real_join(10)


def test_a_failed_start_leaves_no_thread_and_is_unavailable(st, monkeypatch):
    async def broken_setup(_self):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(st._Bridge, "_setup", broken_setup)
    calls = _runtime_stub(monkeypatch)

    with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        _blocking()

    assert (exc_info.value.code, exc_info.value.retryable) == ("unavailable", True)
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert calls == [] and st._state.bridge is None
    deadline = time.monotonic() + 5
    while _bridge_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _bridge_threads() == []  # the half-started loop thread was stopped


@pytest.mark.parametrize("failing", ["config", "recovery_exclusion"])
def test_a_failed_bridge_build_is_unavailable_and_leaves_no_thread_or_open_loop(failing, st, monkeypatch):
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides

    loops: list[asyncio.AbstractEventLoop] = []

    def broken(*args: Any) -> None:
        loops.extend(arg for arg in args if isinstance(arg, asyncio.AbstractEventLoop))
        raise OSError("build failed")

    if failing == "config":
        monkeypatch.setattr(st, "load_embeddings_config", broken)
    else:
        monkeypatch.setattr(llm_provider_overrides, "exclude_loop_from_recovery", broken)
    calls = _runtime_stub(monkeypatch)

    with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        _blocking()

    assert (exc_info.value.code, exc_info.value.retryable) == ("unavailable", True)
    assert isinstance(exc_info.value.__cause__, OSError)
    assert calls == [] and st._state.bridge is None and _bridge_threads() == []
    # A loop made before the failure is closed now, not left to the GC.
    assert [loop.is_closed() for loop in loops] == ([True] if failing == "recovery_exclusion" else [])


def test_a_result_that_lands_at_the_deadline_is_returned(st, monkeypatch):
    class LateFuture:
        """Its wait reports the deadline passed just as the call completes, as a wait that woke too late does."""

        def __init__(self, inner):
            self.inner = inner

        def result(self, timeout=None):
            if timeout is not None:
                self.inner.result(5)
                raise TimeoutError
            return self.inner.result()

        def done(self):
            return self.inner.done()

        def cancelled(self):
            return self.inner.cancelled()

        def cancel(self):
            return self.inner.cancel()

    real_submit = st._Bridge.submit
    monkeypatch.setattr(st._Bridge, "submit", lambda self, *args: LateFuture(real_submit(self, *args)))
    _runtime_stub(monkeypatch)

    assert _blocking(timeout=1) == [VECTOR]


def test_a_call_cancelled_at_the_deadline_raises_a_bridge_error(st, monkeypatch):
    class CancelledAtDeadline:
        """Its wait reports the deadline passed just as a stop cancels the call."""

        def __init__(self, inner):
            self.inner = inner

        def result(self, timeout=None):
            if timeout is not None:
                self.inner.cancel()
                raise TimeoutError
            return self.inner.result()

        def done(self):
            return self.inner.done()

        def cancelled(self):
            return self.inner.cancelled()

        def cancel(self):
            return self.inner.cancel()

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(30)

    real_submit = st._Bridge.submit
    monkeypatch.setattr(st._Bridge, "submit", lambda self, *args: CancelledAtDeadline(real_submit(self, *args)))
    _runtime_stub(monkeypatch, slow)

    with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        _blocking(timeout=1)
    # Not a raw concurrent.futures.CancelledError, and not mislabelled as a timeout.
    assert (type(exc_info.value), exc_info.value.code) == (st.EmbeddingsBridgeError, "cancelled")


def test_completed_calls_leave_no_future_or_task_behind(st, monkeypatch):
    _runtime_stub(monkeypatch)
    for _ in range(20):
        assert _blocking() == [VECTOR]
    bridge = st._state.bridge
    # One more turn of the bridge loop: every completion callback of the 20 calls has run by then.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), bridge.loop).result(5)

    assert bridge.futures == set()
    assert bridge.tasks == set()


def test_stop_cancels_calls_waiting_on_the_semaphore(st, monkeypatch, caplog):
    monkeypatch.setenv("EMBEDDINGS_SYNC_BRIDGE_MAX_INFLIGHT", "1")
    entered = threading.Event()

    async def slow(*_args, **_kwargs):
        entered.set()
        await asyncio.sleep(30)
        return [list(VECTOR)]

    _runtime_stub(monkeypatch, slow)
    first, second = _caught(_blocking), _caught(_blocking)
    threading.Thread(target=first, daemon=True).start()
    assert entered.wait(5)
    threading.Thread(target=second, daemon=True).start()
    _wait_for_pending(st._state.bridge, 2)  # the second call is submitted; it queues on the semaphore
    loop = st._state.bridge.loop

    stop_started = time.monotonic()
    st.stop()
    for body in (first, second):
        deadline = time.monotonic() + 3
        while "ended" not in body.box and time.monotonic() < deadline:
            time.sleep(0.01)
        _assert_shutdown(body.box.get("value"), st)
        assert body.box["ended"] - stop_started < 1

    assert [t for t in asyncio.all_tasks(loop) if not t.done()] == []
    gc.collect()
    assert "Task was destroyed but it is pending" not in caplog.text


def test_stop_keeps_a_bridge_started_during_the_stop(st, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = 0

    async def first_wedges(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            release.wait(10)
        return [list(VECTOR)]

    _runtime_stub(monkeypatch, first_wedges)
    first = _caught(_blocking)
    caller = threading.Thread(target=first, daemon=True)
    caller.start()
    assert entered.wait(5)
    bridge_1 = st._state.bridge
    stopper = threading.Thread(target=st.stop, daemon=True)
    stopper.start()
    try:
        deadline = time.monotonic() + 5
        while not bridge_1.stopping and time.monotonic() < deadline:
            time.sleep(0.01)
        assert bridge_1.stopping

        assert _blocking() == [VECTOR]  # a caller during the stop starts bridge #2
        bridge_2 = st._state.bridge
        assert bridge_2 is not bridge_1
    finally:
        release.set()
        stopper.join(15)
        caller.join(5)

    assert not bridge_1.thread.is_alive()
    assert st._state.bridge is bridge_2 and bridge_2.thread.is_alive()
    st.shutdown()
    assert not bridge_2.thread.is_alive()


# ---- design points 2-5 --------------------------------------------------------------------------


def test_bridge_uses_its_own_batcher_and_service(st, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import async_embeddings as ae
    from tldw_Server_API.app.core.Embeddings import request_batching as rb

    async def bound_here():
        return rb.get_batcher(), ae.get_async_embedding_service()

    seen: dict[str, Any] = {}

    async def probe(*_args, **_kwargs):
        seen["loop"] = asyncio.get_running_loop()
        seen["batcher"], seen["service"] = await bound_here()
        return [list(VECTOR)]

    _runtime_stub(monkeypatch, probe)
    app_loop, app_thread = _loop_thread()
    try:
        app_batcher, app_service = _on(app_loop, bound_here())
        assert _blocking() == [VECTOR]

        assert seen["loop"] is st._state.bridge.loop
        assert seen["batcher"]._loop is seen["loop"] and seen["service"]._loop is seen["loop"]
        assert seen["batcher"] is not app_batcher and seen["service"] is not app_service

        service_shutdowns: list[bool] = []
        real_service_shutdown = seen["service"].shutdown

        async def recorded_shutdown():
            service_shutdowns.append(True)
            await real_service_shutdown()

        monkeypatch.setattr(seen["service"], "shutdown", recorded_shutdown)
        st.stop()
        # The stop pops the bridge loop's batcher and service and shuts them down.
        assert seen["loop"] not in rb._batchers_by_loop and seen["loop"] not in ae._async_services
        assert service_shutdowns == [True]
        assert seen["batcher"]._shutdown_requested is True
    finally:
        _on(app_loop, ae._shutdown_service(app_service))
        with ae._service_lock:
            ae._async_services.pop(app_loop, None)
        with rb._batchers_lock:
            rb._batchers_by_loop.pop(app_loop, None)
        _stop_loop(app_loop, app_thread)


def test_cache_is_shared_between_app_loop_and_bridge(monkeypatch):
    requests = _adapter_stub(monkeypatch)
    text = f"shared-{uuid.uuid4().hex}"

    assert asyncio.run(rt.create_embeddings_batch_async([text], "huggingface", HF_MODEL)) == [VECTOR]
    assert rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL) == [VECTOR]
    assert len(requests) == 1


def test_bridge_start_leaves_cleanup_task_unset_in_task_mode(monkeypatch):
    # _use_thread is read when the cache is built at import, so the env var would change nothing here.
    monkeypatch.setattr(rt.embedding_cache, "_use_thread", False)
    monkeypatch.setattr(rt.embedding_cache, "cleanup_task", None)
    _runtime_stub(monkeypatch)

    assert _blocking() == [VECTOR]
    assert rt.embedding_cache.cleanup_task is None


_IMPORT_PROGRAM = """
import threading

import tldw_Server_API.app.core.Embeddings.provider_runtime
import tldw_Server_API.app.core.Embeddings.sync_loop_thread as st

assert st._state.bridge is None
assert not [t for t in threading.enumerate() if t.name == "embeddings-sync-loop"]
print("no bridge at import", flush=True)
"""


def _run_program(source: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B603  # fixed argv, no shell
        [sys.executable, "-c", textwrap.dedent(source)], capture_output=True, text=True, timeout=timeout, check=False
    )


def test_bridge_is_not_started_at_import():
    result = _run_program(_IMPORT_PROGRAM)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "no bridge at import" in result.stdout


def test_concurrent_first_calls_start_one_thread(st, monkeypatch):
    _runtime_stub(monkeypatch)
    barrier = threading.Barrier(8)
    bodies = [_caught(lambda: (barrier.wait(5), _blocking())[1]) for _ in range(8)]
    threads = [threading.Thread(target=body) for body in bodies]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert [body.box["value"] for body in bodies] == [[VECTOR]] * 8
    assert len(_bridge_threads()) == 1


def test_reset_for_tests_allows_a_new_bridge(st, monkeypatch):
    _runtime_stub(monkeypatch)
    assert _blocking() == [VECTOR]
    first = st._state.bridge

    st.reset_for_tests()
    assert st._state.bridge is None and not first.thread.is_alive()
    assert _blocking() == [VECTOR]
    assert st._state.bridge is not first


_ATEXIT_PROGRAM = """
import atexit

real_register = atexit.register
registered = []


def spy(fn, *args, **kwargs):
    registered.append(f"{fn.__module__}.{fn.__qualname__}")
    return real_register(fn, *args, **kwargs)


atexit.register = spy
import tldw_Server_API.app.core.Embeddings.provider_runtime as rt
import tldw_Server_API.app.core.Embeddings.sync_loop_thread as st


async def fake_batch(texts, *_args, **_kwargs):
    return [[0.25, 0.5] for _ in texts]


rt.create_embeddings_batch_async = fake_batch
rt.create_embeddings_batch_blocking(["x"], "huggingface", "m")  # start
st.stop()
st.reset_for_tests()
rt.create_embeddings_batch_blocking(["x"], "huggingface", "m")  # start again
shutdown = "tldw_Server_API.app.core.Embeddings.sync_loop_thread.shutdown"
cleanup = "tldw_Server_API.app.core.Embeddings.provider_runtime.cleanup_on_exit"
print("registered", registered.count(shutdown), flush=True)
# atexit runs last-registered first: the bridge latches before the runtime closes the bridge loop's clients.
print("latches first", registered.index(shutdown) > registered.index(cleanup), flush=True)
"""


def test_atexit_handler_is_registered_once():
    result = _run_program(_ATEXIT_PROGRAM)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "registered 1" in result.stdout
    assert "latches first True" in result.stdout


def test_stale_pid_bridge_is_discarded(st, monkeypatch):
    _runtime_stub(monkeypatch)
    assert _blocking() == [VECTOR]
    stale = st._state.bridge
    stale.pid = os.getpid() + 1
    try:
        assert _blocking() == [VECTOR]
        assert st._state.bridge is not stale
    finally:
        stale.pid = os.getpid()
        stale.stop(5)


def test_stop_closes_bridge_pools_on_the_bridge_loop(st, monkeypatch):
    monkeypatch.setattr(rt, "_create_async_client", _Client)
    clients: list[_Client] = []

    async def pooled(texts, *_args, **_kwargs):
        clients.append(await rt.connection_manager.get_session("openai"))
        return [list(VECTOR) for _ in texts]

    _runtime_stub(monkeypatch, pooled)
    assert _blocking() == [VECTOR]
    loop = st._state.bridge.loop

    started = time.monotonic()
    st.stop()
    assert time.monotonic() - started < 2  # a clean stop never waits out its timeout
    assert clients[0].created_on is loop
    assert clients[0].closed_on is loop


def test_stop_fails_in_flight_calls_with_a_retryable_shutdown(st, monkeypatch):
    entered = threading.Event()

    async def slow(*_args, **_kwargs):
        entered.set()
        await asyncio.sleep(30)

    _runtime_stub(monkeypatch, slow)
    in_flight = _caught(_blocking)
    caller = threading.Thread(target=in_flight)
    caller.start()
    assert entered.wait(5)

    st.stop()
    caller.join(5)
    _assert_shutdown(in_flight.box.get("value"), st)


def test_a_cleanup_that_raises_never_escapes_stop(st, monkeypatch):
    entered = threading.Event()

    async def slow(*_args, **_kwargs):
        entered.set()
        await asyncio.sleep(30)

    async def broken_close_all() -> None:
        raise ValueError("close-detail-not-for-logs")

    _runtime_stub(monkeypatch, slow)
    monkeypatch.setattr(rt.connection_manager, "close_all", broken_close_all)
    in_flight = _caught(_blocking)
    caller = threading.Thread(target=in_flight)
    caller.start()
    assert entered.wait(5)

    records: list[str] = []
    handler = logger.add(lambda message: records.append(str(message)), level="WARNING")
    try:
        st.stop()
    finally:
        logger.remove(handler)
    caller.join(5)

    _assert_shutdown(in_flight.box.get("value"), st)
    assert st._state.bridge is None
    assert any("ValueError" in record for record in records)
    assert not any("close-detail-not-for-logs" in record for record in records)  # the type only, never the message


def test_stop_creates_no_batcher_or_service(st, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import async_embeddings as ae
    from tldw_Server_API.app.core.Embeddings import request_batching as rb

    _runtime_stub(monkeypatch)
    assert _blocking() == [VECTOR]
    loop = st._state.bridge.loop
    assert loop not in rb._batchers_by_loop and loop not in ae._async_services

    st.stop()
    assert loop not in rb._batchers_by_loop and loop not in ae._async_services


def test_atexit_alone_stops_the_bridge(st, monkeypatch):
    _runtime_stub(monkeypatch)
    assert _blocking() == [VECTOR]
    thread = st._state.bridge.thread

    st.shutdown()  # no lifespan: workers and CLIs rely on the atexit handler alone
    assert not thread.is_alive()


# ---- design point 6: fork (each scenario is its own Python program; a fork never runs inside pytest) -------------

_FORK_PRELUDE = """
import asyncio
import json
import os
import selectors
import signal
import sys
import threading
import time

import tldw_Server_API.app.core.Embeddings.provider_runtime as rt
import tldw_Server_API.app.core.Embeddings.sync_loop_thread as st


async def fake_batch(texts, *_args, **_kwargs):
    return [[0.25, 0.5] for _ in texts]


rt.create_embeddings_batch_async = fake_batch
"""

_FORK_OWN_BRIDGE = _FORK_PRELUDE + """
rt.create_embeddings_batch_blocking(["x"], "huggingface", "m")
parent = st._state.bridge
read_fd, write_fd = os.pipe()
st._thread_state.in_bridge_executor = True  # fork as a bridge executor thread would: the child must not inherit it
pid = os.fork()
if pid == 0:
    os.close(read_fd)
    try:
        rt.create_embeddings_batch_blocking(["x"], "huggingface", "m", timeout=5)
        child = st._state.bridge
        report = {"ident": child.thread.ident, "pid": child.pid, "getpid": os.getpid(), "same": child is parent}
    except BaseException as exc:
        report = {"error": repr(exc)}
    os.write(write_fd, json.dumps(report).encode())
    os._exit(0)
os.close(write_fd)
with selectors.DefaultSelector() as selector:
    selector.register(read_fd, selectors.EVENT_READ)
    ready = selector.select(timeout=10)
child = json.loads(os.read(read_fd, 4096).decode()) if ready else None
done, _ = os.waitpid(pid, os.WNOHANG)
if not done:
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
print(json.dumps({"parent": {"ident": parent.thread.ident, "pid": parent.pid}, "child": child}), flush=True)
"""

_FORK_EXIT = _FORK_PRELUDE + """
from tldw_Server_API.app.core.Embeddings import async_embeddings as ae
from tldw_Server_API.app.core.Embeddings import request_batching as rb


class Client:
    is_closed = False

    async def aclose(self):
        return None


rt._create_async_client = lambda **_kwargs: Client()
app_loop = asyncio.new_event_loop()
threading.Thread(target=app_loop.run_forever, daemon=True).start()


async def app_side():
    rb.get_batcher()
    ae.get_async_embedding_service()
    await rt.connection_manager.get_session("openai")


asyncio.run_coroutine_threadsafe(app_side(), app_loop).result(60)
rt.create_embeddings_batch_blocking(["x"], "huggingface", "m")

pid = os.fork()
if pid == 0:
    sys.exit(0)  # not a pytest process: the child's atexit chain runs
deadline = time.monotonic() + 2
while time.monotonic() < deadline:
    done, _ = os.waitpid(pid, os.WNOHANG)
    if done:
        print("child exited", flush=True)
        break
    time.sleep(0.02)
else:
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    print("child hung", flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_forked_child_starts_its_own_bridge():
    import json

    result = _run_program(_FORK_OWN_BRIDGE)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    child, parent = report["child"], report["parent"]
    assert child is not None and "error" not in child, report
    assert child["same"] is False
    assert child["pid"] == child["getpid"] != parent["pid"]
    assert child["ident"] != parent["ident"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_forked_child_exits_in_under_2_seconds():
    result = _run_program(_FORK_EXIT)
    assert "child hung" not in result.stdout, result.stderr[-2000:]
    assert "child exited" in result.stdout, (result.stdout[-1000:], result.stderr[-2000:])


# ---- design point 7: the raise rule ----------------------------------------------------------------


def test_blocking_call_raises_on_a_thread_with_a_running_loop(st, monkeypatch):
    calls = _runtime_stub(monkeypatch)
    before = _refused("on_event_loop")

    config, override, _ = EMBEDDING_CALL_TARGET_GOLDEN["unconfigured_override"]

    async def on_the_app_loop():
        with pytest.raises(st.EmbeddingsBridgeError) as low_level:
            _blocking()
        # The adapter checks the raise rule before it resolves: no ValueError for the unconfigured override.
        with pytest.raises(st.EmbeddingsBridgeError) as adapter:
            rt.create_embeddings_batch_for_config_blocking(["x"], config, override)
        return low_level.value, adapter.value

    with _error_records() as records:
        errors = asyncio.run(on_the_app_loop())

    assert [error.code for error in errors] == ["on_event_loop", "on_event_loop"]
    assert calls == [] and st._state.bridge is None  # nothing scheduled, no bridge started
    assert any("on_event_loop" in r["message"] and "on_the_app_loop" in r["message"] for r in records)
    assert _refused("on_event_loop") == before + 2


def test_blocking_call_raises_on_the_bridge_thread(st, monkeypatch):
    seen: dict[str, Any] = {}

    async def nested(*_args, **_kwargs):
        try:
            _blocking()
        except st.EmbeddingsBridgeError as exc:
            seen["code"] = exc.code
        return [list(VECTOR)]

    calls = _runtime_stub(monkeypatch, nested)
    before = _refused("on_event_loop")
    with _error_records() as records:
        assert _blocking() == [VECTOR]

    assert seen["code"] == "on_event_loop"
    assert len(calls) == 1  # the nested call scheduled nothing
    assert any("on_event_loop" in r["message"] and "nested" in r["message"] for r in records)
    assert _refused("on_event_loop") == before + 1


def test_blocking_call_raises_from_a_bridge_executor_thread(st, monkeypatch):
    seen: dict[str, Any] = {}
    depth = 0

    def in_the_executor():
        seen["thread"] = threading.current_thread().name
        try:
            _blocking(timeout=5)
        except st.EmbeddingsBridgeError as exc:
            seen["code"] = exc.code

    async def from_the_executor(*_args, **_kwargs):
        nonlocal depth
        depth += 1
        if depth == 1:
            await asyncio.get_running_loop().run_in_executor(None, in_the_executor)
        return [list(VECTOR)]

    _runtime_stub(monkeypatch, from_the_executor)
    before = _refused("reentrant")
    with _error_records() as records:
        assert _blocking() == [VECTOR]

    assert seen["thread"].startswith("embeddings-bridge")
    assert seen.get("code") == "reentrant"
    assert depth == 1  # the nested call scheduled nothing
    assert any("reentrant" in r["message"] and "in_the_executor" in r["message"] for r in records)
    assert _refused("reentrant") == before + 1


# ---- design point 8: timeouts ----------------------------------------------------------------------


def test_timeout_cancels_an_adapter_native_call(st, monkeypatch):
    cancelled = threading.Event()
    attempts: list[int] = []

    async def slow_once(_request):
        attempts.append(1)
        if len(attempts) == 2:  # the first is the warm-up
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.set()
                raise

    _adapter_stub(monkeypatch, slow_once)
    # Warm: bridge start-up does not count against the bound.
    assert rt.create_embeddings_batch_blocking([f"warm-{uuid.uuid4().hex}"], "huggingface", HF_MODEL) == [VECTOR]
    text = f"timeout-{uuid.uuid4().hex}"
    started = time.monotonic()
    with pytest.raises(st.EmbeddingsBridgeTimeout) as exc_info:
        rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL, timeout=0.2)

    assert time.monotonic() - started < 1
    assert isinstance(exc_info.value, TimeoutError) and exc_info.value.retryable is True
    assert cancelled.wait(1)
    assert rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL) == [VECTOR]


def test_timeout_on_the_engine_path_drops_the_result(st, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_SYNC_BRIDGE_WORKERS", "1")
    engine_runs: list[str] = []
    finished = threading.Event()

    def engine_work(delay: float) -> list[list[float]]:
        engine_runs.append(threading.current_thread().name)
        time.sleep(delay)
        finished.set()
        return [list(VECTOR)]

    async def engine(_provider, _request):
        delay = 0.5 if len(engine_runs) == 1 else 0.0  # the run after the warm-up is the slow one
        return await asyncio.get_running_loop().run_in_executor(None, engine_work, delay)

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", engine)
    # Warm: bridge start-up does not count against the bound.
    assert rt.create_embeddings_batch_blocking([f"warm-{uuid.uuid4().hex}"], "huggingface", HF_MODEL) == [VECTOR]
    finished.clear()
    text = f"engine-{uuid.uuid4().hex}"
    started = time.monotonic()
    with pytest.raises(st.EmbeddingsBridgeTimeout):
        rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL, timeout=0.1)
    assert time.monotonic() - started < 0.4
    assert finished.wait(2)

    # The single executor slot frees once the dropped work returns, and its vector never reached the cache.
    assert rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL, timeout=5) == [VECTOR]
    assert len(engine_runs) == 3


# ---- design point 9: only refusals stay HTTPException -------------------------------------------


def test_only_refusals_stay_http_exceptions(st, monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES

    refusals = [HTTPException(403, {"error_code": code, "message": "refused"}) for code in sorted(ADMIN_POLICY_CODES)]
    refusals += [
        HTTPException(503, {"error_code": "credential_store_unavailable", "message": "store"}),
        HTTPException(503, {"error_code": "invalid_provider_credentials", "message": "invalid"}),
        rt._EmbeddingsRequestRefused("Invalid embedding provider configuration"),
    ]
    upstream = [
        (HTTPException(429, "Rate limit exceeded"), 429),
        (HTTPException(502, "HUGGINGFACE embeddings provider error"), 502),
        (HTTPException(503, "Service temporarily unavailable for provider huggingface. Please try again later."), 503),
        (HTTPException(400, "HUGGINGFACE embeddings request rejected"), 400),
        (rt._EmbeddingProviderAuthenticationHTTPException(401), 401),
    ]
    current: dict[str, BaseException] = {}

    async def raising(*_args, **_kwargs):
        raise current["exc"]

    _runtime_stub(monkeypatch, raising)
    for exc in refusals:
        current["exc"] = exc
        with pytest.raises(HTTPException) as caught:
            _blocking()
        assert caught.value is exc
    for exc, status in upstream:
        current["exc"] = exc
        with pytest.raises(st.EmbeddingsBridgeError) as caught:
            _blocking()
        error = caught.value
        assert (error.code, error.status_code, error.detail, error.retryable) == ("upstream", status, exc.detail, False)
        assert isinstance(error, RuntimeError) and not isinstance(error, HTTPException)


def test_cancelled_task_maps_to_bridge_error(st, monkeypatch):
    async def cancelled(*_args, **_kwargs):
        raise asyncio.CancelledError()

    _runtime_stub(monkeypatch, cancelled)
    with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        _blocking()
    assert (exc_info.value.code, exc_info.value.retryable) == ("cancelled", False)


# ---- design point 11: context ------------------------------------------------------------------------


def test_context_reaches_the_bridge_coroutine_and_does_not_leak_back(monkeypatch):
    from tldw_Server_API.app.core.Usage import llm_call_context as lcc

    seen: dict[str, Any] = {}

    async def probe(*_args, **_kwargs):
        logger.info("bridge context probe")
        seen["user_id"] = lcc.current_llm_call_context().user_id
        lcc.bind_llm_call_user(99)  # set inside the bridge: must not reach the caller
        return [list(VECTOR)]

    _runtime_stub(monkeypatch, probe)
    records: list[dict[str, Any]] = []
    handler = logger.add(
        lambda message: records.append(message.record),
        level="INFO",
        filter=lambda record: record["message"] == "bridge context probe",
    )
    try:
        with logger.contextualize(request_id="req-bridge-1"), lcc.llm_call_context(user_id=7):
            assert _blocking() == [VECTOR]
            after = lcc.current_llm_call_context().user_id
    finally:
        logger.remove(handler)

    assert records and records[0]["extra"].get("request_id") == "req-bridge-1"
    assert seen["user_id"] == 7
    assert after == 7


# ---- design point 12: override-store recovery ----------------------------------------------------


@pytest.mark.ambient_llm_provider_override_store
@pytest.mark.usefixtures("engine_must_not_run")
def test_bridge_call_with_an_unloaded_store_fails_closed_without_touching_the_authnz_pool(st, monkeypatch):
    overrides = importlib.import_module("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides")
    pool_reads: list[asyncio.AbstractEventLoop] = []

    async def get_db_pool():
        pool_reads.append(asyncio.get_running_loop())
        raise RuntimeError("no AuthNZ pool in this test")

    monkeypatch.setattr(overrides, "get_db_pool", get_db_pool)
    monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_NEXT_RETRY_AT", 0.0)
    monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_IN_FLIGHT", False)
    assert overrides._OVERRIDE_CACHE_HEALTHY is False  # the import-time, never-loaded store

    with pytest.raises(HTTPException) as exc_info:
        rt.create_embeddings_batch_blocking(["x"], "huggingface", DENIED_MODEL)
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["error_code"] == "credential_store_unavailable"
    # A recovery scheduled on the bridge loop would have run by the end of this turn of it.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0.05), st._state.bridge.loop).result(5)
    assert pool_reads == []

    async def on_an_app_loop():
        with pytest.raises(HTTPException):
            await rt.create_embeddings_batch_async(["x"], "huggingface", DENIED_MODEL)
        await asyncio.sleep(0.05)

    asyncio.run(on_an_app_loop())
    assert len(pool_reads) == 1  # control: the same refusal on an app loop does schedule the refresh


# ---- design point 13: CPU and concurrency ------------------------------------------------------


def _engine_calls_record_their_thread(monkeypatch) -> list[str]:
    """Let the real engine path run down to the Embeddings_Create call, which records its thread."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as ec

    threads: list[str] = []

    def create_embeddings_batch(texts, *_args, **_kwargs):
        threads.append(threading.current_thread().name)
        return [list(VECTOR) for _ in texts]

    def create_embedding(_text, *_args, **_kwargs):
        threads.append(threading.current_thread().name)
        return list(VECTOR)

    monkeypatch.setattr(ec, "create_embeddings_batch", create_embeddings_batch)
    monkeypatch.setattr(ec, "create_embedding", create_embedding)
    return threads


def test_engine_work_runs_on_the_bridge_executor_not_the_loop_thread(monkeypatch):
    threads = _engine_calls_record_their_thread(monkeypatch)
    text = f"engine-thread-{uuid.uuid4().hex}"

    assert rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL, timeout=30) == [VECTOR]
    assert threads and all(name.startswith("embeddings-bridge") for name in threads), threads


def test_inflight_calls_are_bounded(st, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_SYNC_BRIDGE_MAX_INFLIGHT", "2")
    active = peak = 0

    async def counted(texts, *_args, **_kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return [list(VECTOR) for _ in texts]

    _runtime_stub(monkeypatch, counted)
    bodies = [_caught(_blocking) for _ in range(16)]
    threads = [threading.Thread(target=body) for body in bodies]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert [body.box["value"] for body in bodies] == [[VECTOR]] * 16
    assert peak == 2


# ---- design point 14: no per-user governor on the bridge ------------------------------------------


def _governor_spies(monkeypatch) -> list[str]:
    from tldw_Server_API.app.core.Embeddings import rate_limiter as rl

    touched: list[str] = []

    async def governor():
        touched.append("governor")

    async def check_rate_limit_async(self, *_args, **_kwargs):
        touched.append("check_rate_limit_async")
        return True, None

    monkeypatch.setattr(rl, "_get_embeddings_rg_governor", governor)
    monkeypatch.setattr(rl.AsyncRateLimiter, "check_rate_limit_async", check_rate_limit_async)
    return touched


def test_blocking_call_drops_user_id_and_never_touches_the_governor(monkeypatch):
    """The HF engine path runs the batcher, where ``user_id`` gates ``check_rate_limit_async`` (the governor sits behind
    it). The app-loop control below shows the spy is on that path, so ``touched == []`` holds only because the bridge
    dropped ``user_id``."""
    real = rt.create_embeddings_batch_async
    seen: list[Any] = []

    async def recording(*args, **kwargs):
        seen.append(kwargs.get("metadata"))
        return await real(*args, **kwargs)

    monkeypatch.setattr(rt, "create_embeddings_batch_async", recording)
    _engine_calls_record_their_thread(monkeypatch)
    touched = _governor_spies(monkeypatch)
    text = f"governor-{uuid.uuid4().hex}"

    assert rt.create_embeddings_batch_blocking(
        [text], "huggingface", HF_MODEL, metadata={"user_id": "7", "k": 1}, timeout=30
    ) == [VECTOR]
    assert touched == []
    assert seen == [{"k": 1}]

    control = f"governor-control-{uuid.uuid4().hex}"
    assert asyncio.run(real([control], "huggingface", HF_MODEL, metadata={"user_id": "7"})) == [VECTOR]
    assert touched == ["check_rate_limit_async"]  # with user_id, the same path reaches the rate limiter


def test_app_loop_governor_is_untouched_by_the_bridge(st, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import rate_limiter as rl

    app_governor = object()
    monkeypatch.setattr(rl, "_rg_embeddings_governor", app_governor)  # as the app loop left it
    _engine_calls_record_their_thread(monkeypatch)
    touched = _governor_spies(monkeypatch)
    text = f"governor-app-{uuid.uuid4().hex}"

    assert rt.create_embeddings_batch_blocking([text], "huggingface", HF_MODEL, metadata={"user_id": "7"}) == [VECTOR]
    assert rl._rg_embeddings_governor is app_governor
    assert getattr(rl._rg_embeddings_lock, "_loop", None) is not st._state.bridge.loop
    assert touched == []


# ---- denial (M3) ---------------------------------------------------------------------------------


@pytest.mark.parametrize("case", [*POLICY_CASES, UNREADABLE_STORE])
@pytest.mark.usefixtures("engine_must_not_run")
def test_bridge_refuses_an_admin_denied_model(case):
    if case == UNREADABLE_STORE:
        set_provider_override("huggingface", healthy=False)
    else:
        set_provider_override("huggingface", **POLICY_CASES[case][0])

    with pytest.raises(HTTPException) as async_exc:
        asyncio.run(rt.create_embeddings_batch_async(["x"], "huggingface", DENIED_MODEL))
    with pytest.raises(HTTPException) as bridge_exc:
        rt.create_embeddings_batch_blocking(["x"], "huggingface", DENIED_MODEL)

    assert async_exc.value.status_code in {403, 503}
    assert (bridge_exc.value.status_code, bridge_exc.value.detail) == (async_exc.value.status_code, async_exc.value.detail)


def test_bridge_applies_the_denial_on_a_users_own_handle(monkeypatch):
    monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")
    requests = _adapter_stub(monkeypatch)
    handle = asyncio.run(issue(source="user", base_url="https://api.openai.com/v1"))  # issued off the bridge
    assert handle.credential_source == "user"  # the user's own key at its vendor

    def call():
        return rt.create_embeddings_batch_blocking(["x"], "openai", MODEL, credentials=handle)

    set_provider_override("openai", denied_models=[MODEL])
    with pytest.raises(HTTPException) as denied:
        call()
    assert (denied.value.status_code, denied.value.detail["error_code"]) == (403, "model_denied")

    set_provider_override("openai", is_enabled=False)
    with pytest.raises(HTTPException) as disabled:
        call()
    assert (disabled.value.status_code, disabled.value.detail["error_code"]) == (403, "provider_disabled")

    set_provider_override("openai", allowed_models=["some-other-model"])
    assert call() == [VECTOR]  # the user's own key relaxes only the allowlist
    assert len(requests) == 1


# ---- adapters (R10, I6, I9) ------------------------------------------------------------------------


def _one_model(model_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {"embedding_config": {"default_model_id": model_id, "models": {model_id: spec}}}


@pytest.fixture
def server_config(monkeypatch):
    """The runtime's own config: no configured provider, no local URL, no server keys unless a test sets one."""
    settings = rt._config.settings
    monkeypatch.setitem(settings, "EMBEDDING_CONFIG", {})
    monkeypatch.setitem(settings, "LOCAL_API_URL", None)
    for key in ("OPENAI_API_KEY", "COHERE_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setitem(settings, key, None)
    return settings


@pytest.mark.parametrize(
    "case",
    ["openai_qualified", "hf_unqualified_override", "local_api_with_endpoint", "local_without_endpoint", "model_with_colon"],
)
def test_for_config_adapter_passes_the_golden_target(case, monkeypatch, server_config):
    config, override, expected = EMBEDDING_CALL_TARGET_GOLDEN[case]
    monkeypatch.setitem(server_config, "OPENAI_API_KEY", "sk-spec")  # the openai spec names the server's own key
    calls = _runtime_stub(monkeypatch)

    assert rt.create_embeddings_batch_for_config_blocking(["x"], config, override) == [VECTOR]
    call = calls[0]
    assert (call["provider"], call["model_id"], call["api_key"], call["api_url"]) == expected


def test_for_config_adapter_refuses_an_unconfigured_model(st, monkeypatch, server_config):
    config, override, _ = EMBEDDING_CALL_TARGET_GOLDEN["unconfigured_override"]
    calls = _runtime_stub(monkeypatch)

    with pytest.raises(ValueError, match="The selected embedding model is not configured"):
        rt.create_embeddings_batch_for_config_blocking(texts=["x"], user_app_config=config, model_id_override=override)
    assert calls == [] and st._state.bridge is None


def test_adapter_refuses_a_config_that_differs_from_the_runtime(st, monkeypatch, server_config):
    calls = _runtime_stub(monkeypatch)
    config = _one_model("openai:small", {"provider": "openai", "model_name_or_path": "text-embedding-3-small"})
    before = _refused("config_mismatch")

    with _error_records() as records, pytest.raises(st.EmbeddingsBridgeError) as exc_info:
        rt.create_embeddings_batch_for_config_blocking(["x"], config)

    assert exc_info.value.code == "config_mismatch"
    assert "model_name_or_path" in str(exc_info.value)
    assert any("config_mismatch" in r["message"] for r in records)
    assert _refused("config_mismatch") == before + 1
    assert calls == []


def test_adapter_ignores_trust_remote_code_and_dimensions(monkeypatch, server_config):
    calls = _runtime_stub(monkeypatch)
    model = "NovaSearch/stella_en_400M_v5"
    config = _one_model(
        f"huggingface:{model}",
        {"provider": "huggingface", "model_name_or_path": model, "trust_remote_code": False, "dimensions": 384},
    )
    monkeypatch.setitem(server_config, "TRUSTED_HF_REMOTE_CODE_MODELS", ["*stella*"])  # the runtime trusts it

    assert rt.create_embeddings_batch_for_config_blocking(["x"], config) == [VECTOR]
    assert calls[0]["model_id"] == f"huggingface:{model}"


def test_adapter_runs_with_an_empty_spec_key_and_the_server_key(monkeypatch, server_config):
    monkeypatch.setitem(server_config, "OPENAI_API_KEY", "sk-server")
    calls = _runtime_stub(monkeypatch)
    config = _one_model(
        "openai:text-embedding-3-small",
        {"provider": "openai", "model_name_or_path": "text-embedding-3-small", "api_key": ""},
    )

    assert rt.create_embeddings_batch_for_config_blocking(["x"], config) == [VECTOR]
    assert calls[0]["api_key"] is None


def test_adapter_refuses_a_spec_key_that_differs_from_the_runtime_key(st, monkeypatch, server_config):
    monkeypatch.setitem(server_config, "OPENAI_API_KEY", "sk-server-2")
    calls = _runtime_stub(monkeypatch)
    config = _one_model(
        "openai:text-embedding-3-small",
        {"provider": "openai", "model_name_or_path": "text-embedding-3-small", "api_key": "sk-spec-1"},
    )
    records: list[str] = []
    handler = logger.add(lambda message: records.append(str(message)), level="DEBUG")
    try:
        with pytest.raises(st.EmbeddingsBridgeError) as exc_info:
            rt.create_embeddings_batch_for_config_blocking(["x"], config)
    finally:
        logger.remove(handler)

    assert exc_info.value.code == "config_mismatch"
    assert "api_key" in str(exc_info.value)
    for text in [*records, str(exc_info.value), repr(exc_info.value.detail)]:
        assert "sk-spec-1" not in text and "sk-server-2" not in text
    assert calls == []


def test_adapter_skips_the_check_when_no_spec_resolves(server_config):
    # No spec: no config_mismatch and no configured-URL ValueError; the runtime refuses the call by itself.
    with pytest.raises(rt._EmbeddingsRequestRefused):
        rt.create_embeddings_batch_for_config_blocking(["x"], {})


def test_adapter_leaves_the_server_configured_url_to_the_runtime(monkeypatch, server_config):
    url = "http://127.0.0.1:8080/v1"
    monkeypatch.setitem(
        server_config, "EMBEDDING_CONFIG", {"embedding_provider": "local_api", "embedding_api_url": url}
    )
    calls = _runtime_stub(monkeypatch)
    config = _one_model("local_api:nomic-embed-text", {"provider": "local_api", "api_url": url})

    assert rt.create_embeddings_batch_for_config_blocking(["x"], config) == [VECTOR]
    assert calls[0]["api_url"] is None


def test_create_embedding_for_config_returns_one_vector(monkeypatch, server_config):
    _runtime_stub(monkeypatch)
    config, _, _ = EMBEDDING_CALL_TARGET_GOLDEN["hf_unqualified_override"]

    vector = rt.create_embedding_for_config_blocking(
        text="x", user_app_config=config, model_id_override="sentence-transformers/all-MiniLM-L6-v2"
    )
    assert vector == VECTOR


# ---- key, cache and URL (M3, I9) -------------------------------------------------------------------


@pytest.mark.parametrize("case", ["cache_scope_sensitive", "issued_handle"])
def test_credentialed_blocking_call_skips_the_shared_cache_and_breaker(case, monkeypatch):
    def breaker(_provider):
        raise AssertionError("a credentialed call reached the shared circuit breaker")

    monkeypatch.setattr(rt, "get_or_create_circuit_breaker", breaker)
    requests = _adapter_stub(monkeypatch)
    text = f"credentialed-{uuid.uuid4().hex}"
    if case == "cache_scope_sensitive":
        kwargs: dict[str, Any] = {"provider": "huggingface", "model_id": HF_MODEL, "cache_scope_sensitive": True}
    else:
        monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")
        kwargs = {"provider": "openai", "model_id": MODEL, "credentials": asyncio.run(issue())}

    for _ in range(2):
        assert rt.create_embeddings_batch_blocking([text], **kwargs) == [VECTOR]
    assert len(requests) == 2


SERVER_KEY_SENTINELS = {
    "OPENAI_API_KEY": "sentinel-openai-server-key",
    "COHERE_API_KEY": "sentinel-cohere-server-key",
    "GOOGLE_API_KEY": "sentinel-google-server-key",
}


@pytest.mark.parametrize("provider", ["openai", "cohere", "google"])
def test_blocking_call_refuses_a_caller_url_without_a_key(provider, st, monkeypatch):
    from tldw_Server_API.app.core import http_client

    for key, value in SERVER_KEY_SENTINELS.items():
        monkeypatch.setitem(rt._config.settings, key, value)
    fetched: list[Any] = []

    def fetch(*args, **kwargs):
        fetched.append((args, kwargs))
        raise AssertionError("a provider was fetched")

    monkeypatch.setattr(http_client, "fetch", fetch)
    monkeypatch.setattr(http_client, "afetch", fetch)
    requests = _adapter_stub(monkeypatch)

    with pytest.raises(rt._EmbeddingsRequestRefused) as exc_info:
        rt.create_embeddings_batch_blocking(["x"], provider, f"{provider}:m", api_url="https://caller.example/v1")

    assert rt.is_embeddings_refusal(exc_info.value)
    assert st._state.bridge is None  # refused before anything was submitted
    assert fetched == [] and requests == []


def test_blocking_call_allows_a_local_api_url_without_a_key(monkeypatch):
    url = "http://127.0.0.1:8080/v1"
    calls = _runtime_stub(monkeypatch)

    assert rt.create_embeddings_batch_blocking(["x"], "local_api", "local_api:m", api_url=url) == [VECTOR]
    assert rt.create_embeddings_batch_blocking(["x"], "", "local_api:m", api_url=url) == [VECTOR]
    assert [(c["api_url"], c["api_key"]) for c in calls] == [(url, None), (url, None)]


def test_refusal_code_helper():
    denied = HTTPException(403, {"error_code": "model_denied", "message": "denied"})
    assert rt.embeddings_refusal_code(denied) == "model_denied"
    assert rt.embeddings_refusal_code(rt._EmbeddingsRequestRefused("Unknown provider: x")) == "provider_request_invalid"
