from __future__ import annotations

import asyncio
import importlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest


pytestmark = pytest.mark.unit


def _import_shutdown_unified_audit_services():
    sys.modules.pop("tldw_Server_API.app.services.shutdown_unified_audit_services", None)
    return importlib.import_module("tldw_Server_API.app.services.shutdown_unified_audit_services")


@pytest.mark.asyncio
async def test_shutdown_unified_audit_services_runs_steps_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_audit = _import_shutdown_unified_audit_services()
    calls: list[str] = []

    async def _record_cached_audit_services():
        calls.append("cached-audit")

    async def _record_sharing_audit_service(*, guard_exceptions):
        assert guard_exceptions == (RuntimeError, ImportError, ModuleNotFoundError)
        calls.append("sharing")

    async def _record_embeddings_audit_adapter(*, guard_exceptions):
        assert guard_exceptions == (RuntimeError, LookupError)
        calls.append("embeddings")

    async def _record_evaluations_audit_adapter(*, guard_exceptions):
        assert guard_exceptions == (RuntimeError, LookupError)
        calls.append("evaluations")

    monkeypatch.setattr(shutdown_audit, "_shutdown_cached_audit_services", _record_cached_audit_services)
    monkeypatch.setattr(shutdown_audit, "_shutdown_sharing_audit_service", _record_sharing_audit_service)
    monkeypatch.setattr(shutdown_audit, "_shutdown_embeddings_audit_adapter", _record_embeddings_audit_adapter)
    monkeypatch.setattr(shutdown_audit, "_shutdown_evaluations_audit_adapter", _record_evaluations_audit_adapter)

    await shutdown_audit.shutdown_unified_audit_services(
        startup_guard_exceptions=(RuntimeError,),
        import_exceptions=(LookupError,),
    )

    assert calls == ["cached-audit", "sharing", "embeddings", "evaluations"]


@pytest.mark.asyncio
async def test_shutdown_unified_audit_services_handles_import_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_audit = _import_shutdown_unified_audit_services()

    async def _failing_cached_audit_services():
        raise LookupError("boom")

    monkeypatch.setattr(
        shutdown_audit,
        "_shutdown_cached_audit_services",
        _failing_cached_audit_services,
    )

    await shutdown_audit.shutdown_unified_audit_services(
        startup_guard_exceptions=(RuntimeError,),
        import_exceptions=(LookupError,),
    )


@pytest.mark.asyncio
async def test_shutdown_sharing_audit_service_handles_guard_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_audit = _import_shutdown_unified_audit_services()

    async def _failing_shutdown_sharing_audit_service():
        raise RuntimeError("boom")

    monkeypatch.setattr(
        shutdown_audit,
        "_shutdown_sharing_audit_service_service",
        _failing_shutdown_sharing_audit_service,
    )

    await shutdown_audit._shutdown_sharing_audit_service(
        guard_exceptions=(RuntimeError,),
    )


@pytest.mark.asyncio
async def test_shutdown_embeddings_audit_adapter_handles_guard_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_audit = _import_shutdown_unified_audit_services()

    def _failing_shutdown_embeddings_audit_adapter():
        raise RuntimeError("boom")

    monkeypatch.setattr(
        shutdown_audit,
        "_shutdown_embeddings_audit_adapter_service",
        _failing_shutdown_embeddings_audit_adapter,
    )

    await shutdown_audit._shutdown_embeddings_audit_adapter(
        guard_exceptions=(RuntimeError,),
    )


@pytest.mark.asyncio
async def test_shutdown_evaluations_audit_adapter_handles_guard_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_audit = _import_shutdown_unified_audit_services()

    def _failing_shutdown_evaluations_audit_adapter():
        raise RuntimeError("boom")

    monkeypatch.setattr(
        shutdown_audit,
        "_shutdown_evaluations_audit_adapter_service",
        _failing_shutdown_evaluations_audit_adapter,
    )

    await shutdown_audit._shutdown_evaluations_audit_adapter(
        guard_exceptions=(RuntimeError,),
    )


@pytest.mark.parametrize("package", ["Embeddings", "Evaluations"])
def test_stopping_an_adapter_loop_lets_a_write_in_progress_clean_up(package: str) -> None:
    """A write cut off by the closing loop keeps the audit database locked (TASK-16558)."""
    adapter = importlib.import_module(f"tldw_Server_API.app.core.{package}.audit_adapter")
    started, cleaned = threading.Event(), threading.Event()

    async def _write() -> None:
        """Roll back over several loop turns when cancelled."""
        try:
            started.set()
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            cleaned.set()

    loop = adapter._ensure_sync_loop()
    assert loop is not None
    asyncio.run_coroutine_threadsafe(_write(), loop)
    assert started.wait(10)
    adapter._stop_sync_loop()
    assert cleaned.wait(10)


@pytest.mark.parametrize("package", ["Embeddings", "Evaluations"])
def test_first_adapter_calls_made_at_once_share_one_running_loop(monkeypatch, package: str) -> None:
    """A second caller must not start another loop while the first one is still coming up."""
    adapter = importlib.import_module(f"tldw_Server_API.app.core.{package}.audit_adapter")
    adapter._stop_sync_loop()
    make_runner = asyncio.Runner
    started: list[int] = []

    def _slow_runner() -> asyncio.Runner:
        """Widen the gap between starting the thread and running its loop."""
        started.append(1)
        time.sleep(0.2)
        return make_runner()

    monkeypatch.setattr(adapter.asyncio, "Runner", _slow_runner)
    try:
        with ThreadPoolExecutor(4) as pool:
            loops = [call.result(10) for call in [pool.submit(adapter._ensure_sync_loop) for _ in range(4)]]
        assert len(started) == 1
        assert loops[0] is not None and set(loops) == {loops[0]}
        assert asyncio.run_coroutine_threadsafe(asyncio.sleep(0, "ran"), loops[0]).result(10) == "ran"
    finally:
        adapter._stop_sync_loop()


@pytest.mark.parametrize("package", ["Embeddings", "Evaluations"])
def test_an_adapter_loop_that_is_slow_to_start_is_waited_for_not_replaced(monkeypatch, package: str) -> None:
    """A caller that gave up on a slow thread must not make the next one start a second thread."""
    adapter = importlib.import_module(f"tldw_Server_API.app.core.{package}.audit_adapter")
    adapter._stop_sync_loop()
    make_runner = asyncio.Runner
    go = threading.Event()
    started: list[int] = []

    def _held_runner() -> asyncio.Runner:
        """Start only when told to."""
        started.append(1)
        go.wait(30)
        return make_runner()

    monkeypatch.setattr(adapter.asyncio, "Runner", _held_runner)
    try:
        assert adapter._ensure_sync_loop() is None
        go.set()
        loop = next(filter(None, (adapter._ensure_sync_loop() for _ in range(30))))
        assert asyncio.run_coroutine_threadsafe(asyncio.sleep(0, "ran"), loop).result(10) == "ran"
        assert len(started) == 1
    finally:
        go.set()
        adapter._stop_sync_loop()
