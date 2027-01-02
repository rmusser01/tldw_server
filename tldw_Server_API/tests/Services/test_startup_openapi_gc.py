"""The large schema build must release its temporary GC scope before admission."""

from __future__ import annotations

import asyncio
import sys
import threading
from unittest.mock import Mock

import pytest
from fastapi import FastAPI

from tldw_Server_API.app.services import startup_openapi

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Simulate a CPython process with immortal objects but no explicit freeze."""
    gc = Mock()
    gc.isenabled.return_value = True
    gc.get_freeze_count.return_value = 375
    gc.get_objects.return_value = [sys]
    monkeypatch.setattr(startup_openapi, "gc", gc, raising=False)
    return gc


@pytest.mark.parametrize("outcome", ["ready", "error", "cancel"])
async def test_cold_schema_scope(collector: Mock, outcome: str) -> None:
    """Both definition building and encoding run inside the scope, including on cancellation."""
    app = FastAPI()
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    events = []
    collector.freeze.side_effect = lambda: events.append("freeze")
    collector.unfreeze.side_effect = lambda: events.append("restore")

    def build():
        events.append("definitions")
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise AssertionError("Event loop did not resume during schema generation")
        events.append("encoding")
        if outcome == "error":
            raise ValueError("invalid schema")
        app.openapi_schema = {"paths": {}}
        return app.openapi_schema

    app.openapi = build
    task = asyncio.create_task(startup_openapi.warm_openapi_schema(app, large_schema=True))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        if outcome == "cancel":
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()  # nosec B101 -- Cancellation must drain the owned worker.
        release.set()
        if outcome == "ready":
            await task
            await startup_openapi.warm_openapi_schema(app, large_schema=True)
        elif outcome == "error":
            with pytest.raises(ValueError, match="invalid schema"):
                await task
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)

    assert events == ["freeze", "definitions", "encoding", "restore"]  # nosec B101 -- Exactly one cold build.
    collector.disable.assert_not_called()
    collector.set_threshold.assert_not_called()


@pytest.mark.parametrize("owner", ["disabled", "prefork", "restricted", "small"])
async def test_preserve_existing_collector_policy(collector: Mock, owner: str) -> None:
    """Small apps and hosts managing their own collector keep the ordinary path."""
    if owner == "disabled":
        collector.isenabled.return_value = False
    elif owner == "prefork":
        collector.get_objects.return_value = []
    elif owner == "restricted":
        collector.get_objects.side_effect = PermissionError("heap inspection disabled")
    app = FastAPI()
    await startup_openapi.warm_openapi_schema(app, large_schema=owner != "small")
    assert app.openapi_schema is not None  # nosec B101 -- The server still warms the schema.
    collector.freeze.assert_not_called()
    collector.unfreeze.assert_not_called()
