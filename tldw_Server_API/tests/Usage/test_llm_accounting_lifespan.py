"""The app lifespan sets the accounting loop; without it, recording from pool threads would silently stop."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Usage import llm_accounting

pytestmark = pytest.mark.integration


def test_the_app_lifespan_sets_a_running_accounting_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """While the app is up, the accounting loop is set and running."""
    from tldw_Server_API.app.main import app

    monkeypatch.setattr(llm_accounting, "_accounting_loop", None)
    with TestClient(app):
        loop = llm_accounting.get_accounting_loop()
        assert loop is not None and loop.is_running()


def test_the_app_lifespan_installs_the_state_carrying_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """While the app is up, the server loop's default executor carries the LLM call state."""
    from tldw_Server_API.app.core.Usage.llm_roots import LLMStateThreadPoolExecutor
    from tldw_Server_API.app.main import app

    monkeypatch.setattr(llm_accounting, "_accounting_loop", None)
    with TestClient(app):
        loop = llm_accounting.get_accounting_loop()
        assert loop is not None
        assert isinstance(loop._default_executor, LLMStateThreadPoolExecutor)  # noqa: SLF001


def test_the_app_lifespan_finishes_accepted_writes_before_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """A write still running at shutdown finishes; cut off, it kept its database locked (TASK-16558)."""
    from tldw_Server_API.app.main import app

    monkeypatch.setattr(llm_accounting, "_accounting_loop", None)
    release = asyncio.Event()
    finished: list[bool] = []

    async def _write() -> None:
        """Finish only once shutdown has stopped accounting."""
        await release.wait()
        await asyncio.sleep(0.05)
        finished.append(True)

    set_loop = llm_accounting.set_accounting_loop

    def _set_loop(loop: asyncio.AbstractEventLoop | None) -> None:
        """Let the write go on when the app takes the loop away."""
        set_loop(loop)
        if loop is None:
            release.set()

    with TestClient(app):
        monkeypatch.setattr(llm_accounting, "set_accounting_loop", _set_loop)
        assert llm_accounting.submit_accounting(_write) is True

    assert finished == [True]
    assert llm_accounting.get_accounting_loop() is None


@pytest.fixture
def bare_lifespan(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The app lifespan with its startup and shutdown sequences replaced, outside the pytest special cases."""
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.Utils import app_services
    from tldw_Server_API.app.services import (
        lifespan_shutdown_sequence,
        lifespan_startup_sequence,
        shutdown_auth_db_pool,
        startup_auth,
    )

    events: list[str] = []
    pool = SimpleNamespace(close=AsyncMock(side_effect=lambda: events.append("pool closed")))
    startup = AsyncMock(return_value=SimpleNamespace(heavy_startup_handles=None))
    shutdown = AsyncMock()
    monkeypatch.setattr(llm_accounting, "_accounting_loop", None)
    monkeypatch.setattr(app_services, "app_services", lambda: SimpleNamespace(db_pool=pool, session_manager=None))
    monkeypatch.setattr(lifespan_startup_sequence, "run_lifespan_startup_sequence", startup)
    monkeypatch.setattr(lifespan_shutdown_sequence, "run_lifespan_shutdown_sequence", shutdown)
    monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", AsyncMock())
    monkeypatch.setattr(main, "_run_startup_config_validation", lambda: None)
    monkeypatch.setattr(shutdown_auth_db_pool, "is_explicit_pytest_runtime", lambda: False)

    async def write() -> None:
        """Take a few loop turns, then report."""
        await asyncio.sleep(0.05)
        events.append("write finished")

    def submit_from_a_thread() -> None:
        """Hand a write over as a provider call in a worker thread does."""
        worker = threading.Thread(target=llm_accounting.submit_accounting, args=(write,))
        worker.start()
        worker.join()

    return SimpleNamespace(
        run=main.lifespan, events=events, startup=startup, shutdown=shutdown, submit=submit_from_a_thread
    )


async def test_a_write_made_during_shutdown_still_has_the_login_database(bare_lifespan) -> None:
    """Closing the pool first made a late write build a new one, which failed or was never closed."""

    async def _shutdown(**_kwargs) -> None:
        """A provider call finishes while its thread is being joined."""
        bare_lifespan.submit()

    bare_lifespan.shutdown.side_effect = _shutdown
    async with bare_lifespan.run(FastAPI(openapi_url=None)):
        pass
    assert bare_lifespan.events == ["write finished", "pool closed"]


async def test_a_failed_startup_finishes_accepted_writes_before_it_releases_anything(bare_lifespan) -> None:
    """The rollback ends the process too, so it must not cut a write off either."""
    from tldw_Server_API.app.services.startup_rollback import on_startup_failure

    async def _startup(**_kwargs) -> None:
        """Acquire something, accept a write, fail."""
        on_startup_failure(bare_lifespan.events.append, "startup released")
        bare_lifespan.submit()
        raise RuntimeError("startup failed")

    bare_lifespan.startup.side_effect = _startup
    with pytest.raises(RuntimeError, match="startup failed"):
        async with bare_lifespan.run(FastAPI(openapi_url=None)):
            pass
    assert bare_lifespan.events == ["write finished", "startup released"]
    assert llm_accounting.get_accounting_loop() is None
