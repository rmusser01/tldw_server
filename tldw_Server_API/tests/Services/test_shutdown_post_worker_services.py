from __future__ import annotations

import asyncio
import threading

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_run_shutdown_post_worker_non_worker_cleanup_runs_personalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import shutdown_post_worker_services as shutdown_services

    calls: list[dict[str, object]] = []
    recovery_calls: list[str] = []

    async def _record_personalization(**kwargs):
        calls.append(kwargs)

    async def _record_override_recovery() -> None:
        recovery_calls.append("provider-overrides")

    monkeypatch.setattr(
        shutdown_services,
        "_shutdown_personalization_consolidation",
        _record_personalization,
    )
    monkeypatch.setattr(
        shutdown_services,
        "_shutdown_llm_provider_override_recovery",
        _record_override_recovery,
    )

    handles = await shutdown_services.run_shutdown_post_worker_non_worker_cleanup(
        guard_exceptions=(RuntimeError,),
    )

    assert isinstance(handles, shutdown_services.PostWorkerNonWorkerCleanupHandles)
    assert calls == [{"guard_exceptions": (RuntimeError,)}]
    assert recovery_calls == ["provider-overrides"]


@pytest.mark.asyncio
async def test_run_shutdown_post_worker_non_worker_cleanup_reraises_non_guarded_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import shutdown_post_worker_services as shutdown_services

    async def _raise_personalization(**_kwargs):
        raise ValueError("unexpected cleanup failure")

    monkeypatch.setattr(
        shutdown_services,
        "_shutdown_personalization_consolidation",
        _raise_personalization,
    )

    with pytest.raises(ValueError, match="unexpected cleanup failure"):
        await shutdown_services.run_shutdown_post_worker_non_worker_cleanup(
            guard_exceptions=(RuntimeError,),
        )


@pytest.mark.asyncio
async def test_run_shutdown_post_worker_non_worker_cleanup_guards_personalization_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import shutdown_post_worker_services as shutdown_services

    async def _raise_personalization(**_kwargs):
        raise RuntimeError("skip cleanup")

    monkeypatch.setattr(
        shutdown_services,
        "_shutdown_personalization_consolidation",
        _raise_personalization,
    )

    handles = await shutdown_services.run_shutdown_post_worker_non_worker_cleanup(
        guard_exceptions=(RuntimeError,),
    )

    assert isinstance(handles, shutdown_services.PostWorkerNonWorkerCleanupHandles)


@pytest.mark.asyncio
async def test_ocr_shutdown_limit_does_not_wait_for_a_stuck_cleanup_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import managed_processes
    from tldw_Server_API.app.services import shutdown_post_worker_services as shutdown_services

    release, finished = threading.Event(), threading.Event()
    loop, limit = asyncio.get_running_loop(), asyncio.timeout(None)

    def stuck_cleanup() -> bool:
        # Expire the limit from inside the thread, so a slow runner cannot expire it before the thread starts.
        loop.call_soon_threadsafe(lambda: limit.reschedule(loop.time()))
        release.wait(10)
        finished.set()
        return True

    monkeypatch.setattr(managed_processes, "shutdown_managed_processes", stuck_cleanup)
    monkeypatch.setattr(shutdown_services.asyncio, "timeout", lambda _seconds: limit)
    try:
        await shutdown_services.shutdown_owned_ocr()
        assert limit.expired()
        assert not finished.is_set()
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 5)
