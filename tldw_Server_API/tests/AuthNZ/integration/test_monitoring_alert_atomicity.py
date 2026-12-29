"""End-to-end storage invariants for admin and public alert transitions."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps as audit_deps
from tldw_Server_API.app.api.v1.endpoints import monitoring as public
from tldw_Server_API.app.api.v1.endpoints.admin import admin_monitoring as admin
from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    AdminAlertAssignRequest,
    AdminAlertEscalateRequest,
    AdminAlertSnoozeRequest,
)
from tldw_Server_API.app.core.AuthNZ import database as authnz_database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.repos.admin_monitoring_repo import AuthnzAdminMonitoringRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import TopicAlert, TopicMonitoringDB
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
_DEFAULT_ACTOR = object()


def _test_request() -> Request:
    return Request({"type": "http", "method": "POST", "path": "/api/v1/admin/monitoring/alerts", "headers": []})


class _AlertContract:
    """Run identical handler calls against both real AuthNZ transaction implementations."""

    @pytest_asyncio.fixture
    async def alerts(self, pool, tmp_path, monkeypatch):
        repo = AuthnzAdminMonitoringRepo(pool)
        await repo.ensure_schema()
        await repo.clear_state_and_events()
        actor = await ensure_test_user(pool, "alert-actor", "alert-actor@example.org", role="admin")
        other = await ensure_test_user(pool, "alert-other", "alert-other@example.org", role="admin")
        db = TopicMonitoringDB(str(tmp_path / "alerts.db"))
        services = app_services()
        monkeypatch.setattr(authnz_database, "get_settings", lambda: pool.settings)
        monkeypatch.setattr(services, "db_pool", pool)
        audit_log = AsyncMock()
        monkeypatch.setattr(
            audit_deps,
            "get_or_create_audit_service_for_user_id",
            AsyncMock(return_value=SimpleNamespace(log_event=audit_log)),
        )
        return SimpleNamespace(repo=repo, db=db, actor=int(actor), other=int(other), audit_log=audit_log)

    @staticmethod
    def new_alert(alerts: SimpleNamespace) -> int:
        return alerts.db.insert_alert(
            TopicAlert(
                user_id=str(alerts.actor),
                scope_type="user",
                scope_id=str(alerts.actor),
                source="watchlist",
                watchlist_id="w1",
                metadata={"tag": "test"},
            )
        )

    @staticmethod
    async def invoke(alerts: SimpleNamespace, alert_id: int, action: str, *, actor: object = _DEFAULT_ACTOR):
        actor_id = alerts.actor if actor is _DEFAULT_ACTOR else actor
        common = {"request": _test_request(), "principal": SimpleNamespace(user_id=actor_id)}
        if action in {"read", "acknowledged", "dismissed"}:
            handler = {
                "read": public.mark_alert_read,
                "acknowledged": public.acknowledge_alert,
                "dismissed": public.dismiss_alert,
            }[action]
            return await handler(alert_id=alert_id, db=alerts.db, **common)
        if action in {"assigned", "unassigned"}:
            handler = admin.assign_alert
            payload = AdminAlertAssignRequest(assigned_to_user_id=alerts.other if action == "assigned" else None)
        elif action == "snoozed":
            handler = admin.snooze_alert
            payload = AdminAlertSnoozeRequest(snoozed_until=datetime(2032, 1, 1, tzinfo=timezone.utc))
        else:
            handler = admin.escalate_alert
            payload = AdminAlertEscalateRequest(severity="critical")
        return await handler(
            alert_identity=f"alert:00{alert_id}", payload=payload, runtime_alerts_db=alerts.db, **common
        )

    async def test_rejected_history_rolls_back_and_retry_is_idempotent(self, alerts, monkeypatch):
        """Reject the actual insert at the storage layer after a successful state write."""
        repo = alerts.repo
        original = repo.db_pool.transaction
        inserted = []

        @asynccontextmanager
        async def fail_after_insert(*args, **kwargs):
            async with original(*args, **kwargs) as conn:
                yield conn
                query = "SELECT COUNT(*) FROM admin_alert_events"
                if repo.db_pool.pool:
                    count = await conn.fetchval(query)
                else:
                    count = (await (await conn.execute(query)).fetchone())[0]
                if count:
                    inserted.append(count)
                    raise RuntimeError("forced history commit failure")

        for action in ("assigned", "snoozed", "escalated", "dismissed", "acknowledged", "read"):
            alert_id = self.new_alert(alerts)
            identity = f"alert:{alert_id}"
            await repo.clear_state_and_events()
            inserted.clear()
            with monkeypatch.context() as patch:
                patch.setattr(repo.db_pool, "transaction", fail_after_insert)
                if action in {"assigned", "snoozed", "escalated"}:
                    with pytest.raises(HTTPException) as exc_info:
                        await self.invoke(alerts, alert_id, action)
                    assert exc_info.value.status_code == 500
                else:
                    with pytest.raises((HTTPException, DatabaseError, RuntimeError)):
                        await self.invoke(alerts, alert_id, action)
            assert inserted == [1]
            assert not await repo.list_alert_states([identity]), action
            assert not await repo.list_alert_events(alert_identity=identity), action
            assert not alerts.db.get_alert(alert_id)["is_read"], action
            first = await self.invoke(alerts, alert_id, action)
            replay = await self.invoke(alerts, alert_id, action)
            assert first == replay
            assert first.item.alert_identity == identity
            events = await repo.list_alert_events(alert_identity=identity)
            assert [(e["action"], e["actor_user_id"]) for e in events] == [(action, alerts.actor)]
            assert events[0]["alert_identity"] == identity

    async def test_runtime_read_repair_after_commit(self, alerts, monkeypatch):
        for action in ("read", "acknowledged", "dismissed"):
            alert_id = self.new_alert(alerts)
            identity = f"alert:{alert_id}"
            mark_read = alerts.db.mark_read

            def unavailable(_):
                raise RuntimeError("runtime offline")

            with monkeypatch.context() as patch:
                patch.setattr(alerts.db, "mark_read", unavailable)
                with pytest.raises((RuntimeError, HTTPException)):
                    await self.invoke(alerts, alert_id, action)
            assert not alerts.db.get_alert(alert_id)["is_read"]
            events = await alerts.repo.list_alert_events(alert_identity=identity)
            assert [(e["action"], e["actor_user_id"]) for e in events] == [(action, alerts.actor)]
            assert json.loads(events[0]["details_json"]) == {"alert_id": alert_id}

            def lost_reply(value, mark_read=mark_read):
                assert mark_read(value)
                raise RuntimeError("response lost")

            with monkeypatch.context() as patch:
                patch.setattr(alerts.db, "mark_read", lost_reply)
                with pytest.raises((RuntimeError, HTTPException)):
                    await self.invoke(alerts, alert_id, action)
            read_at = alerts.db.get_alert(alert_id)["read_at"]
            result = await self.invoke(alerts, alert_id, action)
            assert (result.status, result.id, result.item.is_read) == ("ok", alert_id, True)
            assert result.item.read_at == read_at
            assert result.item.metadata == {"tag": "test"}
            assert bool(result.item.acknowledged_at) == (action == "acknowledged")
            assert bool(result.item.dismissed_at) == (action == "dismissed")
            assert await alerts.repo.list_alert_events(alert_identity=identity) == events

    async def test_concurrent_actions_do_not_erase_each_other(self, alerts):
        alert_id = self.new_alert(alerts)
        identity = f"alert:{alert_id}"
        await asyncio.gather(
            self.invoke(alerts, alert_id, "assigned"),
            self.invoke(alerts, alert_id, "assigned"),
            self.invoke(alerts, alert_id, "snoozed", actor=alerts.other),
            self.invoke(alerts, alert_id, "acknowledged"),
            self.invoke(alerts, alert_id, "dismissed", actor=alerts.other),
        )
        (state,) = await alerts.repo.list_alert_states([identity])
        assert state["assigned_to_user_id"] == alerts.other
        assert state["snoozed_until"] and state["dismissed_at"] and state["acknowledged_at"]
        events = await alerts.repo.list_alert_events(alert_identity=identity)
        assert sorted((e["action"], e["actor_user_id"]) for e in events) == [
            ("acknowledged", alerts.actor),
            ("assigned", alerts.actor),
            ("dismissed", alerts.other),
            ("snoozed", alerts.other),
        ]
        await self.invoke(alerts, alert_id, "unassigned")
        await self.invoke(alerts, alert_id, "assigned")
        events = await alerts.repo.list_alert_events(alert_identity=identity)
        assert [e["action"] for e in events[:2]] == ["assigned", "unassigned"]

    async def test_snooze_replay_compares_the_instant_and_preserves_the_original_event(self, alerts):
        alert_id = self.new_alert(alerts)
        identity = f"alert:{alert_id}"
        first = await self.invoke(alerts, alert_id, "snoozed")
        original = await alerts.repo.list_alert_events(alert_identity=identity)

        async def snooze(when: str, actor: int):
            return await admin.snooze_alert(
                alert_identity=identity,
                payload=AdminAlertSnoozeRequest(snoozed_until=datetime.fromisoformat(when)),
                runtime_alerts_db=alerts.db,
                request=_test_request(),
                principal=SimpleNamespace(user_id=actor),
            )

        replay = await snooze("2031-12-31T19:00:00-05:00", alerts.actor)
        assert await alerts.repo.list_alert_events(alert_identity=identity) == original
        assert replay == first
        alerts.audit_log.assert_awaited_once()
        await snooze("2032-01-01T00:00:00.000001+00:00", alerts.actor)
        await snooze("2032-01-01T00:00:00.000001+00:00", alerts.other)
        events = await alerts.repo.list_alert_events(alert_identity=identity)
        assert [event["actor_user_id"] for event in events] == [alerts.other, alerts.actor, alerts.actor]

    async def test_read_retry_recognizes_compact_history_but_ignores_invalid_details(self, alerts):
        for details_format in ("compact", "invalid", "mismatched", "nonobject"):
            alert_id = self.new_alert(alerts)
            identity = f"alert:{alert_id}"
            details = {
                "compact": json.dumps({"alert_id": alert_id}, separators=(",", ":")),
                "invalid": "not-json",
                "nonobject": "null",
                "mismatched": json.dumps({"alert_id": alert_id + 1}),
            }[details_format]
            await alerts.repo.append_alert_event(
                alert_identity=identity, action="read", actor_user_id=alerts.actor, details_json=details
            )
            result = await self.invoke(alerts, alert_id, "read")
            assert result.item.is_read
            events = await alerts.repo.list_alert_events(alert_identity=identity)
            assert len(events) == (1 if details_format == "compact" else 2)
            assert json.loads(events[0]["details_json"]) == {"alert_id": alert_id}

    async def test_history_orders_new_events_by_instant_before_limiting(self, alerts):
        identity = f"alert:{self.new_alert(alerts)}"
        for action, when in (
            ("read", "2032-01-01T01:00:00+01:00"),
            ("assigned", "2032-01-01T00:00:00Z"),
            ("snoozed", "2032-01-01T00:00:00.000001Z"),
        ):
            await alerts.repo.append_alert_event(
                alert_identity=identity, action=action, actor_user_id=alerts.actor, details_json="{}", created_at=when
            )
        for target in (identity, None):
            result = await admin.list_alert_history(alert_identity=target, limit=2, principal=SimpleNamespace())
            assert [item.action for item in result.items] == ["snoozed", "assigned"]

    async def test_repair_reuses_original_actor_even_after_another_reader(self, alerts):
        """A later reader must not lose attribution when the first reader retries."""
        alert_id = self.new_alert(alerts)
        identity = f"alert:{alert_id}"
        await self.invoke(alerts, alert_id, "acknowledged")
        await self.invoke(alerts, alert_id, "acknowledged", actor=alerts.other)
        await self.invoke(alerts, alert_id, "acknowledged")
        events = await alerts.repo.list_alert_events(alert_identity=identity)
        assert [e["actor_user_id"] for e in events] == [alerts.other, alerts.actor]

    async def test_divergent_legacy_overlay_must_not_be_mistaken_for_a_retry(self, alerts):
        alert_id = self.new_alert(alerts)
        identity = f"alert:{alert_id}"
        await self.invoke(alerts, alert_id, "assigned")
        # A pre-fix writer could commit an unassignment and lose its history.
        await alerts.repo.upsert_alert_state(
            alert_identity=identity, assigned_to_user_id=None, updated_by_user_id=alerts.other
        )
        repaired = await self.invoke(alerts, alert_id, "assigned")
        assert repaired.item.assigned_to_user_id == alerts.other
        assert await self.invoke(alerts, alert_id, "assigned") == repaired
        events = await alerts.repo.list_alert_events(alert_identity=identity)
        assert len(events) == 2

    async def test_previously_read_alert_retries_and_missing_alerts_never_commit(self, alerts):
        alert_id = self.new_alert(alerts)
        assert alerts.db.mark_read(alert_id)
        read_at = alerts.db.get_alert(alert_id)["read_at"]
        result = await self.invoke(alerts, alert_id, "dismissed")
        assert result.item.read_at == read_at
        assert result.item.dismissed_at
        with pytest.raises(HTTPException) as error:
            await self.invoke(alerts, alert_id + 1, "dismissed")
        assert error.value.status_code == 404
        assert not await alerts.repo.list_alert_events(alert_identity=f"alert:{alert_id + 1}")

    async def test_telemetry_failure_is_best_effort(self, alerts, monkeypatch):
        alert_id = self.new_alert(alerts)
        monkeypatch.setattr(
            audit_deps,
            "get_or_create_audit_service_for_user_id",
            AsyncMock(side_effect=DatabaseError("offline")),
        )
        await self.invoke(alerts, alert_id, "assigned")
        await self.invoke(alerts, alert_id, "dismissed")
        events = await alerts.repo.list_alert_events(alert_identity=f"alert:{alert_id}")
        assert [e["action"] for e in events] == ["dismissed", "assigned"]

    async def test_system_actor_without_user_id_retries_idempotently(self, alerts):
        alert_id = self.new_alert(alerts)
        identity = f"alert:{alert_id}"
        first = await self.invoke(alerts, alert_id, "escalated", actor=None)
        replay = await self.invoke(alerts, alert_id, "escalated", actor=None)
        assert first == replay
        events = await alerts.repo.list_alert_events(alert_identity=identity)
        assert [(e["action"], e["actor_user_id"]) for e in events] == [("escalated", None)]


class TestSQLite(_AlertContract):
    async def test_overlay_and_event_share_sqlite_transaction_without_returning(self, alerts, monkeypatch):
        """Both inserts must work on SQLite versions without RETURNING support."""
        original = alerts.repo.db_pool.transaction
        writers = []

        @asynccontextmanager
        async def legacy_transaction(*args, **kwargs):
            async with original(*args, **kwargs) as conn:
                async def execute(sql, *params):
                    if "insert into admin_alert_" in sql.lower():
                        assert "returning" not in sql.lower()
                        writers.append(conn)
                    return await conn.execute(sql, *params)

                yield SimpleNamespace(execute=execute)

        monkeypatch.setattr(alerts.repo.db_pool, "transaction", legacy_transaction)
        alert_id = self.new_alert(alerts)
        await self.invoke(alerts, alert_id, "assigned")
        assert len(writers) == 2 and writers[0] is writers[1]
        (event,) = await alerts.repo.list_alert_events(alert_identity=f"alert:{alert_id}")
        assert event["action"] == "assigned"

    async def test_prior_whole_second_timestamp_does_not_hide_a_later_action(self, alerts):
        alert_id = self.new_alert(alerts)
        identity = f"alert:{alert_id}"
        await self.invoke(alerts, alert_id, "assigned")
        await self.invoke(alerts, alert_id, "unassigned")
        # Restore the exact timestamp shapes emitted by older SQLite writers.
        async with alerts.repo.db_pool.transaction() as conn:
            await conn.execute(
                "UPDATE admin_alert_events SET created_at = CASE action WHEN 'assigned' THEN ? ELSE ? END "
                "WHERE alert_identity = ?",
                ("2032-01-01T00:00:00Z", "2032-01-01T00:00:00.000001+00:00", identity),
            )
        await self.invoke(alerts, alert_id, "unassigned")
        assert len(await alerts.repo.list_alert_events(alert_identity=identity)) == 2
        for target in (identity, None):
            (latest,) = await alerts.repo.list_alert_events(alert_identity=target, limit=1)
            assert latest["action"] == "unassigned"

    @pytest_asyncio.fixture
    async def pool(self, tmp_path: Path):
        settings = Settings(
            AUTH_MODE="multi_user",
            DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}",
            JWT_SECRET_KEY=secrets.token_hex(32),
        )
        pool = DatabasePool(settings)
        await pool.initialize()
        try:
            yield pool
        finally:
            await pool.close()


class TestPostgres(_AlertContract):
    @pytest_asyncio.fixture
    async def pool(self, isolated_test_environment):
        """Give each worker its own database and a pool on this test's event loop."""
        pool = DatabasePool(Settings(DATABASE_URL=os.environ["TEST_DATABASE_URL"]))
        await pool.initialize()
        try:
            assert pool.pool
            yield pool
        finally:
            await pool.close()
