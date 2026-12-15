"""The active FastAPI worker lifespan owns the periodic Companion refresh."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.main import app
from tldw_Server_API.app.services import (
    admin_personalization_service,
    personalization_consolidation,
    startup_worker_groups,
)


@pytest.mark.parametrize(
    ("enabled", "disabled", "expected", "same_loop"),
    [
        (True, "0", True, True),
        (True, "0", True, False),
        (False, "0", False, False),
        (True, "1", False, False),
        (False, "1", False, False),
    ],
)
def test_active_lifespan_runs_periodic_ticks_and_stops_once_per_enabled_session(
    tmp_path, monkeypatch, enabled, disabled, expected, same_loop
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(settings, "PERSONALIZATION_ENABLED", enabled, raising=False)
    monkeypatch.setenv("DISABLE_PERSONALIZATION_CONSOLIDATION", disabled)
    db = PersonalizationDB.for_user("1")
    db.update_profile("1", enabled=1)
    db.create_companion_goal(user_id="1", title="Lifespan goal", description=None, goal_type="manual", config={})
    service = personalization_consolidation.PersonalizationConsolidationService(
        personalization_consolidation.ConsolidationConfig(interval_seconds=0.04)
    )
    monkeypatch.setattr(personalization_consolidation, "_singleton", service)
    start, stop = AsyncMock(wraps=service.start), AsyncMock(wraps=service.stop)
    monkeypatch.setattr(service, "start", start)
    monkeypatch.setattr(service, "stop", stop)
    # Run the real bootstrap, catalog and shutdown sequence, isolating other worker families.
    providers = startup_worker_groups.startup_worker_spec_providers()
    monkeypatch.setattr(
        startup_worker_groups,
        "startup_worker_spec_providers",
        lambda: tuple(
            provider for provider in providers if provider.__module__.endswith(".startup_auxiliary_services")
        ),
    )

    async def next_tick(previous):
        async with asyncio.timeout(3):
            while True:
                tick = (await admin_personalization_service.get_status())["last_ticks"].get("1")
                if tick and tick != previous:
                    return tick
                await asyncio.sleep(0.01)

    async def cycle(pass_number):
        previous = service.get_status()["last_ticks"].get("1")
        async with app.router.lifespan_context(app):
            if expected:
                first = await next_tick(previous)
                await next_tick(first)
                assert service.get_status()["running"]  # nosec B101
                assert db.list_companion_knowledge_cards("1")[0]["card_type"] == "active_goal_signal"  # nosec B101
            assert start.await_count == (pass_number if expected else 0)  # nosec B101
            if pass_number == 2:
                assert await admin_personalization_service.trigger_consolidation("1") == {
                    "status": "ok",
                    "user_id": "1",
                }  # nosec B101
        assert stop.await_count == (pass_number if expected else 0)  # nosec B101
        assert not service.get_status()["running"]  # nosec B101

    if same_loop:
        # The host keeps this loop alive. Process teardown normally shuts down its default executor.
        from tldw_Server_API.app.services import shutdown_executor_resources

        monkeypatch.setattr(shutdown_executor_resources, "_shutdown_default_executor", AsyncMock())
        with asyncio.Runner() as runner:
            runner.run(cycle(1))
            runner.run(cycle(2))
    else:
        asyncio.run(cycle(1))
        asyncio.run(cycle(2))
