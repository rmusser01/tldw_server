"""Shared concurrency contract for SQLite and PostgreSQL admin monitoring."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.AuthNZ.repos.admin_monitoring_repo import AuthnzAdminMonitoringRepo
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

if TYPE_CHECKING:
    import pytest

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def check_concurrent_alert_state(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Race independent changes to both a new alert and a previously updated alert."""
    repo = AuthnzAdminMonitoringRepo(pool)
    await repo.ensure_schema()
    actor = await ensure_test_user(pool, "alert-actor", role="admin")
    assignee = await ensure_test_user(pool, "alert-assignee", role="admin")
    changes = {
        "acknowledged": {"acknowledged_at": "2026-03-10T10:00:00Z"},
        "assigned": {"assigned_to_user_id": assignee},
        "snoozed": {"snoozed_until": "2026-03-10T11:00:00Z"},
    }
    previous = {"dismissed_at": "2026-03-10T09:00:00Z", "escalated_severity": "critical"}
    await repo.upsert_alert_state(alert_identity="existing", updated_by_user_id=assignee, **previous)

    for identity in ("empty", "existing"):
        results = await _race_updates(pool, identity, actor, list(changes.values()), monkeypatch)
        for result, change in zip(results, changes.values(), strict=True):
            assert result.items() >= change.items()
            assert result["updated_by_user_id"] == actor
        state, = await repo.list_alert_states([identity])
        for change in changes.values():
            assert state.items() >= change.items()
        if identity == "existing":
            assert state.items() >= previous.items()
        else:
            assert state["dismissed_at"] is None and state["escalated_severity"] is None

        for minute, (action, details) in enumerate(changes.items()):
            await repo.append_alert_event(
                alert_identity=identity, action=action, actor_user_id=actor,
                details_json=json.dumps(details), created_at=f"2026-03-10T10:0{minute}:00Z",
            )

        for field in ("assigned_to_user_id", "snoozed_until", "acknowledged_at", "dismissed_at", "escalated_severity"):
            state[field] = None
            for _ in range(2):
                cleared = await repo.upsert_alert_state(
                    alert_identity=identity, updated_by_user_id=assignee, **{field: None},
                )
                assert cleared["updated_by_user_id"] == assignee
                assert all(cleared[key] == state[key] for key in state if key not in {"updated_at", "updated_by_user_id"})

        assert await repo.list_alert_states([identity]) == [cleared]
        history = await repo.list_alert_events(alert_identity=identity)
        assert [event["action"] for event in history] == list(reversed(changes))
        for event in history:
            assert event["actor_user_id"] == actor
            assert json.loads(event["details_json"]) == changes[event["action"]]


async def _race_updates(
    pool: DatabasePool,
    identity: str,
    actor: int,
    changes: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """Release writers together before acquiring their independent write connections."""
    barrier = asyncio.Barrier(len(changes))
    transaction = pool.transaction

    @asynccontextmanager
    async def synchronized_transaction():
        # Any stale reads before BEGIN IMMEDIATE now observe the same snapshot.
        await asyncio.wait_for(barrier.wait(), timeout=10)
        async with transaction() as conn:
            yield conn

    async def update(change: dict[str, Any]) -> dict[str, Any]:
        repo = AuthnzAdminMonitoringRepo(pool)
        if pool.pool is not None:
            # PostgreSQL issues one autocommit statement on an acquired connection.
            await asyncio.wait_for(barrier.wait(), timeout=10)
        return await repo.upsert_alert_state(alert_identity=identity, updated_by_user_id=actor, **change)

    with monkeypatch.context() as scoped:
        if pool.pool is None:
            scoped.setattr(pool, "transaction", synchronized_transaction)
        return await asyncio.gather(*(update(change) for change in changes))
