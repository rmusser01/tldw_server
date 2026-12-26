"""The app lifespan sets the accounting loop; without it, recording from pool threads would silently stop."""

import asyncio

import pytest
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
