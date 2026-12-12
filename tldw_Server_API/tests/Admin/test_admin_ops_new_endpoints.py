"""Tests for new admin_ops endpoints: realtime stats, compliance posture,
incident SLA metrics, incident notifications, and email deliveries.

Tests exercise service functions directly (not HTTP) following the monkeypatch +
JSON store isolation pattern established in test_incidents_service.py and
test_admin_api_key_usage.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from fastapi import HTTPException


class _LoggerStub:
    def __init__(self) -> None:
        self.debug_records: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.warning_records: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.debug_records.append((message, args, kwargs))

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warning_records.append((message, args, kwargs))


# ---------------------------------------------------------------------------
# Shared fixture: isolate the JSON store to a temp directory
# ---------------------------------------------------------------------------


def _configure_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Any, Path]:
    """Redirect the system-ops JSON store to *tmp_path*."""
    from tldw_Server_API.app.services import admin_system_ops_service

    store_path = tmp_path / "system_ops.json"
    monkeypatch.setattr(admin_system_ops_service, "_STORE_PATH", store_path)
    return admin_system_ops_service, store_path


async def _create_incident(
    service: Any,
    *,
    title: str = "Queue backlog",
    status: str = "investigating",
    severity: str = "high",
    summary: str = "Jobs delayed",
    tags: list[str] | None = None,
    actor: str = "alice_admin",
) -> dict[str, Any]:
    """Helper to create an incident with sensible defaults."""
    return await service.create_incident(
        title=title,
        status=status,
        severity=severity,
        summary=summary,
        tags=tags or ["queue"],
        actor=actor,
    )


class TestSystemOpsStoreIntegrity:
    """All store mutations fail closed when durable state is unreadable."""

    def test_unrelated_write_does_not_replace_corrupted_durable_state(
        self,
        monkeypatch,
        tmp_path,
    ):
        service, store_path = _configure_store(monkeypatch, tmp_path)
        corrupted = b'{"webhook_pending_events":[{"event_id":"durable"}]'
        store_path.write_bytes(corrupted)

        with pytest.raises(ValueError, match="valid JSON"):
            service.update_maintenance_state(
                enabled=True,
                message="Scheduled maintenance",
                allowlist_user_ids=[],
                allowlist_emails=[],
                actor="admin_user",
            )

        assert store_path.read_bytes() == corrupted


# ═══════════════════════════════════════════════════════════════════════════
# 1. Incident SLA Metrics
# ═══════════════════════════════════════════════════════════════════════════


class TestIncidentSlaMetrics:
    """Tests for the SLA metrics logic that computes MTTA and MTTR from incidents."""

    def test_sla_metrics_computes_mtta_and_mttr(self, monkeypatch, tmp_path):
        """Incidents with acknowledged_at and resolved_at yield correct averages."""
        service, store_path = _configure_store(monkeypatch, tmp_path)

        now = datetime.now(timezone.utc)

        # Seed store with two incidents having known timestamps
        store_data = service._default_store()
        store_data["incidents"] = [
            {
                "id": "inc_aaa",
                "title": "Outage A",
                "status": "resolved",
                "severity": "high",
                "summary": None,
                "tags": [],
                "created_at": (now - timedelta(minutes=60)).isoformat(),
                "updated_at": now.isoformat(),
                "acknowledged_at": (now - timedelta(minutes=50)).isoformat(),
                "resolved_at": (now - timedelta(minutes=30)).isoformat(),
                "created_by": "bot",
                "updated_by": "bot",
                "timeline": [],
                "assigned_to_user_id": None,
                "assigned_to_label": None,
                "root_cause": None,
                "impact": None,
                "action_items": [],
            },
            {
                "id": "inc_bbb",
                "title": "Outage B",
                "status": "resolved",
                "severity": "medium",
                "summary": None,
                "tags": [],
                "created_at": (now - timedelta(minutes=120)).isoformat(),
                "updated_at": now.isoformat(),
                "acknowledged_at": (now - timedelta(minutes=100)).isoformat(),
                "resolved_at": (now - timedelta(minutes=60)).isoformat(),
                "created_by": "bot",
                "updated_by": "bot",
                "timeline": [],
                "assigned_to_user_id": None,
                "assigned_to_label": None,
                "root_cause": None,
                "impact": None,
                "action_items": [],
            },
        ]
        store_path.write_text(json.dumps(store_data), encoding="utf-8")

        # list_incidents computes mtta_minutes and mttr_minutes per incident
        incidents, total = service.list_incidents(
            status=None,
            severity=None,
            tag=None,
            limit=10000,
            offset=0,
        )

        assert total == 2

        # Incident A: MTTA = 10 min (60-50), MTTR = 30 min (60-30)
        inc_a = next(i for i in incidents if i["id"] == "inc_aaa")
        assert inc_a["mtta_minutes"] == 10.0
        assert inc_a["mttr_minutes"] == 30.0

        # Incident B: MTTA = 20 min (120-100), MTTR = 60 min (120-60)
        inc_b = next(i for i in incidents if i["id"] == "inc_bbb")
        assert inc_b["mtta_minutes"] == 20.0
        assert inc_b["mttr_minutes"] == 60.0

    async def test_sla_metrics_null_when_not_acknowledged(self, monkeypatch, tmp_path):
        """Open incidents without acknowledged_at have null MTTA."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        await service.create_incident(
            title="New issue",
            status="open",
            severity="low",
            summary="Just opened",
            tags=[],
            actor="bot",
        )

        incidents, _ = service.list_incidents(
            status=None,
            severity=None,
            tag=None,
            limit=100,
            offset=0,
        )

        assert len(incidents) == 1
        # Open incident: no acknowledged_at, no resolved_at
        assert incidents[0]["mtta_minutes"] is None
        assert incidents[0]["mttr_minutes"] is None

    def test_sla_metrics_null_mttr_when_not_resolved(self, monkeypatch, tmp_path):
        """Acknowledged but unresolved incidents have MTTA but null MTTR."""
        service, store_path = _configure_store(monkeypatch, tmp_path)

        now = datetime.now(timezone.utc)
        store_data = service._default_store()
        store_data["incidents"] = [
            {
                "id": "inc_ccc",
                "title": "In progress",
                "status": "investigating",
                "severity": "high",
                "summary": None,
                "tags": [],
                "created_at": (now - timedelta(minutes=30)).isoformat(),
                "updated_at": now.isoformat(),
                "acknowledged_at": (now - timedelta(minutes=25)).isoformat(),
                "resolved_at": None,
                "created_by": "bot",
                "updated_by": "bot",
                "timeline": [],
                "assigned_to_user_id": None,
                "assigned_to_label": None,
                "root_cause": None,
                "impact": None,
                "action_items": [],
            },
        ]
        store_path.write_text(json.dumps(store_data), encoding="utf-8")

        incidents, total = service.list_incidents(
            status=None,
            severity=None,
            tag=None,
            limit=100,
            offset=0,
        )

        assert total == 1
        assert incidents[0]["mtta_minutes"] == 5.0  # 30 - 25
        assert incidents[0]["mttr_minutes"] is None

    def test_sla_metrics_empty_incidents(self, monkeypatch, tmp_path):
        """No incidents yields empty list and zero total."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        incidents, total = service.list_incidents(
            status=None,
            severity=None,
            tag=None,
            limit=100,
            offset=0,
        )

        assert total == 0
        assert incidents == []


# ═══════════════════════════════════════════════════════════════════════════
# 2. Incident Notifications
# ═══════════════════════════════════════════════════════════════════════════


class TestIncidentNotifications:
    """Tests for notify_incident_stakeholders service function."""

    async def test_notify_sends_to_all_recipients(self, monkeypatch, tmp_path):
        """All recipients receive notification and timeline event is added."""
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)

        # Mock the email service so no real emails are sent
        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=True)

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )

        result = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["alice@example.com", "bob@example.com", "carol@example.com"],
            message="Please review the incident.",
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-key-0001",
        )

        assert result["incident_id"] == incident["id"]
        assert len(result["notifications"]) == 3
        assert all(n["status"] == "sent" for n in result["notifications"])

        # Verify timeline event was appended to the incident
        updated = service.get_incident(incident_id=incident["id"])
        timeline_msgs = [e["message"] for e in updated["timeline"]]
        assert sum("requested for 3" in msg for msg in timeline_msgs) == 1

    async def test_notify_handles_partial_failure(self, monkeypatch, tmp_path):
        """When one send fails, results include both sent and failed entries."""
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)

        call_count = 0

        async def _send_email_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if kwargs.get("to_email") == "fail@example.com":
                raise RuntimeError("SMTP connection refused")
            return True

        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = _send_email_side_effect

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )

        result = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["ok1@example.com", "fail@example.com", "ok2@example.com"],
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-key-0002",
        )

        statuses = {n["email"]: n["status"] for n in result["notifications"]}
        assert statuses["ok1@example.com"] == "sent"
        assert statuses["fail@example.com"] == "failed"
        assert statuses["ok2@example.com"] == "sent"

        # Timeline records the durable request before provider delivery.
        updated = service.get_incident(incident_id=incident["id"])
        timeline_msgs = [e["message"] for e in updated["timeline"]]
        assert sum("requested for 3" in msg for msg in timeline_msgs) == 1

    async def test_delivery_outcomes_survive_replay_and_only_failures_are_retried(self, monkeypatch, tmp_path):
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        mail = mock.MagicMock()
        mail.send_email = mock.AsyncMock(side_effect=[True, False, RuntimeError("provider"), False, False])
        monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.email_service.get_email_service", lambda: mail)
        request = {"incident_id": incident["id"], "actor_id": "user:7", "actor": "operator"}
        recipients = ["a@example.test", "b@example.test", "c@example.test"]
        original = {**request, "recipients": recipients, "idempotency_key": "stakeholder-outcome-00001"}
        result = await service.notify_incident_stakeholders(**original)
        await service.notify_incident_stakeholders(**original)
        failed = [row["email"] for row in result["notifications"] if row["status"] == "failed"]
        await service.notify_incident_stakeholders(
            **request, recipients=failed, idempotency_key="stakeholder-outcome-00002",
        )
        assert [call.kwargs["to_email"] for call in mail.send_email.await_args_list] == recipients + recipients[1:]
        timeline = service.get_incident(incident_id=incident["id"])["timeline"]
        assert [event["message"] for event in timeline if event["message"].startswith("Stakeholder delivery")] == [
            "Stakeholder delivery: 1 sent, 2 failed", "Stakeholder delivery: 0 sent, 2 failed",
        ]

    async def test_replay_repairs_interrupted_outcome_without_resending(self, monkeypatch, tmp_path):
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        mail = mock.MagicMock()
        mail.send_email = mock.AsyncMock(return_value=True)
        monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.email_service.get_email_service", lambda: mail)
        request = {
            "incident_id": incident["id"], "actor_id": 7, "recipients": ["ops@example.test"],
            "idempotency_key": "stakeholder-interrupted-summary",
        }
        with monkeypatch.context() as context:
            context.setattr(service, "_add_incident_event_prepared", mock.AsyncMock(side_effect=OSError("interrupted")))
            with pytest.raises(OSError, match="interrupted"):
                await service.notify_incident_stakeholders(**request)
        replay = await service.notify_incident_stakeholders(**request)
        assert replay["replayed"] is True
        assert mail.send_email.await_count == 1
        event = service.get_incident(incident_id=incident["id"])["timeline"][-1]
        assert event["message"] == "Stakeholder delivery: 1 sent, 0 failed"

    async def test_notify_records_false_provider_result_as_failed(
        self,
        monkeypatch,
        tmp_path,
    ):
        """A provider rejection returned as False must not be recorded as sent."""
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=False)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )

        result = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["ops@example.com"],
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-false-result-0001",
        )

        assert result["notifications"] == [
            {
                "email": "ops@example.com",
                "status": "failed",
                "error": "Delivery failed",
            }
        ]

    async def test_notify_provider_setup_failure_preserves_pending_for_retry(
        self,
        monkeypatch,
        tmp_path,
    ):
        """Provider setup happens before a recipient crosses the send boundary."""
        service, store_path = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=True)
        setup_attempts = 0

        def get_email_service():
            nonlocal setup_attempts
            setup_attempts += 1
            if setup_attempts == 1:
                raise RuntimeError("provider unavailable")
            return mock_email_svc

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            get_email_service,
        )
        command = {
            "incident_id": incident["id"],
            "recipients": ["ops@example.com"],
            "actor": "admin_user",
            "actor_id": "user:7",
            "idempotency_key": "stakeholder-notify-provider-setup-0001",
        }

        with pytest.raises(RuntimeError, match="provider unavailable"):
            await service.notify_incident_stakeholders(**command)

        stored = json.loads(store_path.read_text(encoding="utf-8"))
        recipient = stored["incident_stakeholder_notification_commands"][0][
            "recipients"
        ][0]
        assert recipient["status"] == "pending"

        replay = await service.notify_incident_stakeholders(**command)

        assert replay["replayed"] is True
        assert replay["notifications"][0]["status"] == "sent"
        mock_email_svc.send_email.assert_awaited_once()

    async def test_notify_nonexistent_incident_raises(self, monkeypatch, tmp_path):
        """Notifying a nonexistent incident raises ValueError."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        with pytest.raises(ValueError, match="not_found"):
            await service.notify_incident_stakeholders(
                incident_id="inc_does_not_exist",
                recipients=["someone@example.com"],
                actor="admin_user",
                actor_id="user:7",
                idempotency_key="stakeholder-notify-key-0003",
            )

    async def test_notify_empty_recipients_skipped(self, monkeypatch, tmp_path):
        """Blank recipient strings are skipped."""
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)

        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=True)

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )

        result = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["", "  ", "valid@example.com"],
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-key-0004",
        )

        # Only the non-blank recipient should have been processed
        assert len(result["notifications"]) == 1
        assert result["notifications"][0]["email"] == "valid@example.com"

    async def test_notify_replay_does_not_resend_and_changed_request_conflicts(
        self,
        monkeypatch,
        tmp_path,
    ):
        """A scoped replay returns the durable result without another provider call."""
        from tldw_Server_API.app.core.Admin_Webhooks.domain import (
            WebhookError,
            WebhookErrorCode,
        )

        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=True)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )

        first = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["ops@example.com"],
            message="Investigating",
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-replay-0001",
        )
        replay = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["ops@example.com"],
            message="Investigating",
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-replay-0001",
        )

        assert first["replayed"] is False
        assert replay["replayed"] is True
        assert replay["command_id"] == first["command_id"]
        assert mock_email_svc.send_email.await_count == 1

        with pytest.raises(WebhookError) as exc_info:
            await service.notify_incident_stakeholders(
                incident_id=incident["id"],
                recipients=["ops@example.com"],
                message="Different message",
                actor="admin_user",
                actor_id="user:7",
                idempotency_key="stakeholder-notify-replay-0001",
            )
        assert exc_info.value.code is WebhookErrorCode.IDEMPOTENCY_CONFLICT
        assert mock_email_svc.send_email.await_count == 1

    async def test_notify_ambiguous_result_write_is_not_resent(
        self,
        monkeypatch,
        tmp_path,
    ):
        """A crash after provider acceptance leaves an at-most-once unknown claim."""
        service, _ = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        sends: list[str] = []

        class RecordingEmailService:
            async def send_email(self, *, to_email: str, **kwargs: object) -> bool:
                del kwargs
                sends.append(to_email)
                return True

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: RecordingEmailService(),
        )
        original_write = service._atomic_write_store
        write_count = 0

        def fail_result_write(path, store):
            nonlocal write_count
            write_count += 1
            if write_count == 3:
                raise OSError("injected result publication failure")
            original_write(path, store)

        monkeypatch.setattr(service, "_atomic_write_store", fail_result_write)
        with pytest.raises(OSError, match="injected result publication failure"):
            await service.notify_incident_stakeholders(
                incident_id=incident["id"],
                recipients=["ops@example.com"],
                message="Investigating",
                actor="admin_user",
                actor_id="user:7",
                idempotency_key="stakeholder-notify-ambiguous-0001",
            )

        monkeypatch.setattr(service, "_atomic_write_store", original_write)
        replay = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["ops@example.com"],
            message="Investigating",
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-ambiguous-0001",
        )

        assert sends == ["ops@example.com"]
        assert replay["replayed"] is True
        assert replay["notifications"] == [
            {
                "email": "ops@example.com",
                "status": "unknown",
                "error": "Delivery outcome is unknown; the recipient was not resent",
            }
        ]

    async def test_notify_replay_rejects_a_corrupted_command_timestamp(
        self,
        monkeypatch,
        tmp_path,
    ):
        """Durable command records fail closed when their timestamp is malformed."""
        service, store_path = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=True)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )
        await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["ops@example.com"],
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-corrupt-0001",
        )
        stored = json.loads(store_path.read_text(encoding="utf-8"))
        stored["incident_stakeholder_notification_commands"][0]["created_at"] = "not-a-time"
        store_path.write_text(json.dumps(stored), encoding="utf-8")

        with pytest.raises(ValueError, match="timestamp"):
            await service.notify_incident_stakeholders(
                incident_id=incident["id"],
                recipients=["ops@example.com"],
                actor="admin_user",
                actor_id="user:7",
                idempotency_key="stakeholder-notify-corrupt-0001",
            )
        assert mock_email_svc.send_email.await_count == 1

    @pytest.mark.parametrize("uncertain_status", ["sending", "unknown"])
    async def test_notify_prunes_only_expired_terminal_commands_at_capacity(
        self,
        monkeypatch,
        tmp_path,
        uncertain_status,
    ):
        """A completed command older than the replay window must not exhaust capacity."""
        service, store_path = _configure_store(monkeypatch, tmp_path)
        incident = await _create_incident(service)
        fixed_now = datetime(2026, 9, 1, 12, tzinfo=timezone.utc)
        monkeypatch.setattr(service, "_STAKEHOLDER_NOTIFICATION_COMMAND_LIMIT", 3)
        monkeypatch.setattr(service, "_now_iso", lambda: fixed_now.isoformat())

        def completed_command(index: int, created_at: datetime) -> dict[str, Any]:
            return {
                "command_id": f"sha256:{index:064x}",
                "request_fingerprint": f"hmac-sha256:{index:064x}",
                "incident_id": incident["id"],
                "subject": "Incident update",
                "text_body": "Incident update",
                "recipients": [
                    {"email": f"ops{index}@example.com", "status": "sent", "error": None}
                ],
                "created_at": created_at.isoformat(),
            }

        expired = completed_command(1, fixed_now - timedelta(days=31))
        retained = completed_command(2, fixed_now - timedelta(days=1))
        unknown = completed_command(3, fixed_now - timedelta(days=31))
        unknown["recipients"][0]["status"] = uncertain_status
        stored = json.loads(store_path.read_text(encoding="utf-8"))
        stored["incident_stakeholder_notification_commands"] = [
            expired,
            retained,
            unknown,
        ]
        store_path.write_text(json.dumps(stored), encoding="utf-8")

        mock_email_svc = mock.MagicMock()
        mock_email_svc.send_email = mock.AsyncMock(return_value=True)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.email_service.get_email_service",
            lambda: mock_email_svc,
        )

        result = await service.notify_incident_stakeholders(
            incident_id=incident["id"],
            recipients=["new@example.com"],
            actor="admin_user",
            actor_id="user:7",
            idempotency_key="stakeholder-notify-retention-0001",
        )

        commands = json.loads(store_path.read_text(encoding="utf-8"))[
            "incident_stakeholder_notification_commands"
        ]
        assert {command["command_id"] for command in commands} == {
            retained["command_id"],
            unknown["command_id"],
            result["command_id"],
        }
        mock_email_svc.send_email.assert_awaited_once()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Email Deliveries
# ═══════════════════════════════════════════════════════════════════════════


class TestEmailDeliveries:
    """Tests for record_email_delivery and list_email_deliveries."""

    def test_record_and_list_email_deliveries(self, monkeypatch, tmp_path):
        """Record several deliveries and retrieve them with pagination."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        for i in range(5):
            service.record_email_delivery(
                recipient=f"user{i}@example.com",
                subject=f"Subject {i}",
                template="welcome",
                status="sent",
            )

        items, total = service.list_email_deliveries(limit=3, offset=0)

        assert total == 5
        assert len(items) == 3
        # Newest first
        assert items[0]["recipient"] == "user4@example.com"

    def test_email_delivery_order_uses_append_order_for_timestamp_ties(self, monkeypatch, tmp_path):
        """Records with equal timestamps still list the most recent append first."""
        service, _ = _configure_store(monkeypatch, tmp_path)
        monkeypatch.setattr(service, "_now_iso", lambda: "2026-04-26T01:00:00Z")

        for i in range(5):
            service.record_email_delivery(
                recipient=f"user{i}@example.com",
                subject=f"Subject {i}",
                template="welcome",
                status="sent",
            )

        items, total = service.list_email_deliveries(limit=3, offset=0)

        assert total == 5
        assert [item["recipient"] for item in items] == [
            "user4@example.com",
            "user3@example.com",
            "user2@example.com",
        ]

    def test_email_delivery_pagination_offset(self, monkeypatch, tmp_path):
        """Offset parameter correctly skips entries."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        for i in range(5):
            service.record_email_delivery(
                recipient=f"user{i}@example.com",
                subject=f"Subject {i}",
                template=None,
                status="sent",
            )

        items, total = service.list_email_deliveries(limit=10, offset=2)

        assert total == 5
        assert len(items) == 3  # 5 - 2 offset

    def test_email_delivery_status_filter(self, monkeypatch, tmp_path):
        """Filtering by status returns only matching entries."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        service.record_email_delivery(
            recipient="ok@example.com",
            subject="Test",
            template=None,
            status="sent",
        )
        service.record_email_delivery(
            recipient="fail@example.com",
            subject="Test",
            template=None,
            status="failed",
            error="SMTP error",
        )
        service.record_email_delivery(
            recipient="ok2@example.com",
            subject="Test",
            template=None,
            status="sent",
        )

        items, total = service.list_email_deliveries(status="failed")

        assert total == 1
        assert items[0]["recipient"] == "fail@example.com"
        assert items[0]["error"] == "SMTP error"

    def test_email_delivery_empty_log(self, monkeypatch, tmp_path):
        """Empty delivery log returns zero total and empty list."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        items, total = service.list_email_deliveries()

        assert total == 0
        assert items == []

    def test_email_delivery_record_fields(self, monkeypatch, tmp_path):
        """Each recorded delivery has all expected fields."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        entry = service.record_email_delivery(
            recipient="test@example.com",
            subject="Welcome!",
            template="onboarding",
            status="sent",
            error=None,
        )

        assert entry["id"].startswith("edl_")
        assert entry["recipient"] == "test@example.com"
        assert entry["subject"] == "Welcome!"
        assert entry["template"] == "onboarding"
        assert entry["status"] == "sent"
        assert entry["error"] is None
        assert entry["sent_at"] is not None

    def test_email_delivery_log_cap(self, monkeypatch, tmp_path):
        """Log is capped at _EMAIL_DELIVERY_LOG_CAP entries."""
        service, _ = _configure_store(monkeypatch, tmp_path)

        cap = service._EMAIL_DELIVERY_LOG_CAP

        # Record cap + 10 entries
        for i in range(cap + 10):
            service.record_email_delivery(
                recipient=f"user{i}@example.com",
                subject="Cap test",
                template=None,
                status="sent",
            )

        items, total = service.list_email_deliveries(limit=cap + 100)

        # Total should not exceed the cap
        assert total <= cap


# ═══════════════════════════════════════════════════════════════════════════
# 4. Realtime Stats (endpoint logic uses ACP session store)
# ═══════════════════════════════════════════════════════════════════════════


class TestRealtimeStats:
    """Test the realtime stats logic.

    The ``get_realtime_stats`` endpoint is async and depends on the ACP
    session store.  We test the aggregation logic by mocking the store.
    """

    @pytest.mark.asyncio
    async def test_realtime_stats_returns_active_sessions_and_tokens(self, monkeypatch):
        """When ACP store is available, stats reflect session counts and tokens."""
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        # Mock the ACP session store
        mock_store = mock.AsyncMock()
        mock_store.list_sessions.return_value = ([], 7)  # 7 active sessions
        mock_store.get_agent_metrics.return_value = [
            {"total_prompt_tokens": 100, "total_completion_tokens": 50, "total_tokens": 150},
            {"total_prompt_tokens": 200, "total_completion_tokens": 100, "total_tokens": 300},
        ]

        async def _fake_get_acp_session_store():
            return mock_store

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        # Patch the import inside the endpoint
        monkeypatch.setattr(
            "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
            _fake_get_acp_session_store,
        )

        mock_principal = mock.MagicMock()
        result = await admin_ops.get_realtime_stats(principal=mock_principal)

        assert result["active_sessions"] == 7
        assert result["tokens_today"]["prompt"] == 300
        assert result["tokens_today"]["completion"] == 150
        assert result["tokens_today"]["total"] == 450

    @pytest.mark.asyncio
    async def test_realtime_stats_graceful_degradation(self, monkeypatch):
        """When ACP store is unavailable, stats return zeroed values."""
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        logger_stub = _LoggerStub()
        monkeypatch.setattr(admin_ops, "logger", logger_stub)
        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        # Make the ACP import raise so the endpoint hits the except branch
        def _raise_import(*args, **kwargs):
            raise RuntimeError("ACP not available")

        monkeypatch.setattr(
            "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
            _raise_import,
        )

        mock_principal = mock.MagicMock()
        result = await admin_ops.get_realtime_stats(principal=mock_principal)

        assert result["active_sessions"] == 0
        assert result["tokens_today"]["prompt"] == 0
        assert result["tokens_today"]["completion"] == 0
        assert result["tokens_today"]["total"] == 0
        assert logger_stub.debug_records == [("Realtime stats: ACP session store unavailable", (), {})]


# ═══════════════════════════════════════════════════════════════════════════
# 5. Compliance Posture (endpoint logic queries the DB pool)
# ═══════════════════════════════════════════════════════════════════════════


class TestCompliancePosture:
    """Test the compliance posture aggregation logic.

    The endpoint queries AuthNZ tables directly, so we mock the DB pool.
    """

    @pytest.mark.asyncio
    async def test_compliance_posture_computes_mfa_adoption(self, monkeypatch):
        """MFA adoption rate is computed correctly from user counts."""
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        # Mock the database pool (SQLite path: pool attribute is None)
        mock_pool = mock.AsyncMock()
        mock_pool.pool = None  # Indicates SQLite

        call_index = 0

        async def _fake_fetchone(query, *args):
            nonlocal call_index
            call_index += 1
            if "users" in query:
                # 10 total active users, 6 with MFA enabled
                return {"total": 10, "mfa_on": 6}
            elif "api_keys" in query:
                # 8 active keys, 5 within rotation threshold
                return {"total": 8, "compliant": 5}
            return None

        mock_pool.fetchone = _fake_fetchone

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.database.get_db_pool",
            mock.AsyncMock(return_value=mock_pool),
        )

        mock_principal = mock.MagicMock()
        result = await admin_ops.get_compliance_posture(principal=mock_principal)

        assert result["total_users"] == 10
        assert result["mfa_enabled_count"] == 6
        assert result["mfa_adoption_pct"] == 60.0
        assert result["keys_total"] == 8
        assert result["key_rotation_compliance_pct"] == 62.5
        assert result["keys_needing_rotation"] == 3
        # Overall: 60*0.4 + 62.5*0.4 + 20 = 24 + 25 + 20 = 69.0
        assert result["overall_score"] == 69.0
        assert result["audit_logging_enabled"] is None
        assert result["audit_basis"] == "assumed_baseline"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failed", ["mfa_adoption", "api_key_rotation"])
    async def test_each_compliance_source_has_independent_availability(self, monkeypatch, failed):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(admin_ops, "_require_platform_admin", lambda _: None)
        monkeypatch.setattr(admin_ops._database, "get_db_pool", mock.AsyncMock())
        for query in ("mfa_adoption", "api_key_rotation"):
            result = mock.AsyncMock(side_effect=OSError("offline")) if query == failed else mock.AsyncMock(return_value=(8, 0))
            monkeypatch.setattr(admin_ops.compliance_stats, query, result)
        result = await admin_ops.get_compliance_posture(principal=mock.MagicMock())
        assert result["overall_score"] is None
        assert result["mfa_adoption_pct"] == (None if failed == "mfa_adoption" else 0.0)
        assert result["key_rotation_compliance_pct"] == (None if failed == "api_key_rotation" else 0.0)
        from tldw_Server_API.app.services.compliance_reports import build_compliance_html_report

        report = build_compliance_html_report(result)
        assert "Incomplete" in report and "Unavailable" in report and "0%" in report
        assert "assumed" in report.lower()

    @pytest.mark.asyncio
    async def test_compliance_posture_handles_no_users(self, monkeypatch):
        """Zero users yields zeroed metrics without error."""
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        mock_pool = mock.AsyncMock()
        mock_pool.pool = None

        async def _fake_fetchone(query, *args):
            if "users" in query:
                return {"total": 0, "mfa_on": 0}
            elif "api_keys" in query:
                return {"total": 0, "compliant": 0}
            return None

        mock_pool.fetchone = _fake_fetchone

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.database.get_db_pool",
            mock.AsyncMock(return_value=mock_pool),
        )

        mock_principal = mock.MagicMock()
        result = await admin_ops.get_compliance_posture(principal=mock_principal)

        assert result["total_users"] == 0
        assert result["mfa_adoption_pct"] == 0.0
        assert result["key_rotation_compliance_pct"] == 0.0
        # Overall: 0*0.4 + 0*0.4 + 20 = 20.0
        assert result["overall_score"] == 20.0

    @pytest.mark.asyncio
    async def test_compliance_posture_handles_db_error_gracefully(self, monkeypatch):
        """Unavailable source data has no measured grade or numeric counts."""
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        logger_stub = _LoggerStub()
        monkeypatch.setattr(admin_ops.compliance_stats, "logger", logger_stub)
        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        mock_pool = mock.AsyncMock()
        mock_pool.pool = None

        async def _raise_always(query, *args):
            raise RuntimeError("DB unavailable")

        mock_pool.fetchone = _raise_always

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.database.get_db_pool",
            mock.AsyncMock(return_value=mock_pool),
        )

        mock_principal = mock.MagicMock()
        result = await admin_ops.get_compliance_posture(principal=mock_principal)

        assert result["total_users"] is None
        assert result["mfa_adoption_pct"] is None
        assert result["key_rotation_compliance_pct"] is None
        assert result["overall_score"] is None
        assert logger_stub.warning_records == [
            ("compliance/posture: MFA query failed", (), {}),
            ("compliance/posture: API key rotation query failed", (), {}),
        ]

    @pytest.mark.asyncio
    async def test_compliance_posture_overall_score_capped_at_100(self, monkeypatch):
        """Overall score never exceeds 100 even with perfect compliance."""
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        mock_pool = mock.AsyncMock()
        mock_pool.pool = None

        async def _fake_fetchone(query, *args):
            if "users" in query:
                return {"total": 10, "mfa_on": 10}  # 100% MFA
            elif "api_keys" in query:
                return {"total": 5, "compliant": 5}  # 100% rotation
            return None

        mock_pool.fetchone = _fake_fetchone

        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.database.get_db_pool",
            mock.AsyncMock(return_value=mock_pool),
        )

        mock_principal = mock.MagicMock()
        result = await admin_ops.get_compliance_posture(principal=mock_principal)

        # 100*0.4 + 100*0.4 + 20 = 100.0 (capped)
        assert result["overall_score"] == 100.0


class TestAdminOpsErrorSanitization:
    """Direct endpoint tests for narrow admin_ops fallback sanitization."""

    @pytest.mark.asyncio
    async def test_disabled_billing_analytics_is_unavailable(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(admin_ops, "_require_platform_admin", lambda _: None)
        monkeypatch.setattr("tldw_Server_API.app.core.Billing.runtime_flags.is_billing_enabled", lambda: False)
        with pytest.raises(HTTPException) as error:
            await admin_ops.get_billing_analytics(principal=mock.MagicMock())
        assert error.value.status_code == 503
        assert "unavailable" in error.value.detail.lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rows, expected",
        [
            ([], (0, 0)),
            (
                [
                    {
                        "status": "active",
                        "price_usd_monthly": 12.34,
                        "price_usd_yearly": None,
                        "plan_name": "pro",
                        "plan_display_name": None,
                        "subscription_count": 1,
                        "yearly_count": 1,
                        "trial_count": 0,
                    }
                ],
                (1234, 1),
            ),
        ],
    )
    async def test_hosted_analytics_measures_the_ledger(self, monkeypatch, rows, expected):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(admin_ops, "_require_platform_admin", lambda _: None)
        monkeypatch.setattr("tldw_Server_API.app.core.Billing.runtime_flags.is_billing_enabled", lambda: True)
        monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", mock.AsyncMock())
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.repos.billing_repo.AuthnzBillingRepo.list_subscription_analytics",
            mock.AsyncMock(return_value=rows),
        )
        result = await admin_ops.get_billing_analytics(principal=mock.MagicMock())
        assert (result["mrr_cents"], result["subscriber_count"]) == expected

    @pytest.mark.asyncio
    async def test_billing_analytics_sanitizes_backend_warning_log(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        class _ExplodingBillingRepo:
            def __init__(self, db_pool: object) -> None:
                self.db_pool = db_pool

            async def list_subscription_analytics(self):
                raise RuntimeError("billing backend exploded at /private/billing.db")

        logger_stub = _LoggerStub()
        monkeypatch.setattr(admin_ops, "logger", logger_stub)
        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Billing.runtime_flags.is_billing_enabled",
            lambda: True,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.repos.billing_repo.AuthnzBillingRepo",
            _ExplodingBillingRepo,
        )
        monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", mock.AsyncMock(return_value=object()))

        with pytest.raises(HTTPException) as error:
            await admin_ops.get_billing_analytics(principal=mock.MagicMock())
        assert error.value.status_code == 503
        assert "unavailable" in error.value.detail.lower()
        assert "/private/" not in error.value.detail
        assert logger_stub.warning_records == [("billing/analytics: failed to compute metrics", (), {})]

    @pytest.mark.asyncio
    async def test_get_dependency_uptime_sanitizes_backend_error(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        def _raise_uptime(name: str, days: int) -> dict[str, Any]:
            _ = (name, days)
            raise OSError("uptime backend exploded")

        monkeypatch.setattr("tldw_Server_API.app.services.admin_system_ops_service.get_uptime_stats", _raise_uptime)

        with pytest.raises(HTTPException) as exc_info:
            await admin_ops.get_dependency_uptime(
                name="authnz",
                days=30,
                principal=mock.MagicMock(),
            )

        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "Failed to get dependency uptime"

    @pytest.mark.asyncio
    async def test_list_email_deliveries_sanitizes_backend_error(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        def _raise_deliveries(*, limit: int, offset: int, status: str | None):
            _ = (limit, offset, status)
            raise OSError("email delivery backend exploded")

        monkeypatch.setattr("tldw_Server_API.app.services.admin_system_ops_service.list_email_deliveries", _raise_deliveries)

        with pytest.raises(HTTPException) as exc_info:
            await admin_ops.list_email_deliveries(
                limit=50,
                offset=0,
                status=None,
                principal=mock.MagicMock(),
            )

        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "Failed to list email deliveries"

    @pytest.mark.asyncio
    async def test_list_email_deliveries_returns_canonical_pagination(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.admin.admin_ops._require_platform_admin",
            lambda _: None,
        )

        def _list_deliveries(*, limit: int, offset: int, status: str | None):
            assert limit == 2
            assert offset == 1
            assert status == "failed"
            return ([{"id": "delivery-2"}], 3)

        monkeypatch.setattr("tldw_Server_API.app.services.admin_system_ops_service.list_email_deliveries", _list_deliveries)

        response = await admin_ops.list_email_deliveries(
            limit=2,
            offset=1,
            status="failed",
            principal=mock.MagicMock(),
        )
        payload = response.model_dump(mode="json")

        assert payload["items"] == [
            {
                "id": "delivery-2",
                "recipient": "",
                "subject": "",
                "template": None,
                "status": "",
                "error": None,
                "sent_at": None,
            }
        ]
        assert payload["total"] == 3
        assert payload["limit"] == 2
        assert payload["offset"] == 1
        assert payload["pagination"] == {
            "mode": "offset",
            "limit": 2,
            "offset": 1,
            "total": 3,
            "has_more": True,
            "next_offset": 3,
        }
        assert payload["has_more"] is True
        assert payload["next_offset"] == 3

    @pytest.mark.asyncio
    async def test_reload_llm_pricing_catalog_sanitizes_backend_error_log(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        def _raise_reload() -> None:
            raise RuntimeError("pricing reload exploded at /private/pricing.json")

        messages: list[str] = []
        sink_id = admin_ops.logger.add(lambda message: messages.append(str(message)), level="ERROR")
        monkeypatch.setattr("tldw_Server_API.app.core.Usage.pricing_catalog.reset_pricing_catalog", _raise_reload)

        try:
            with pytest.raises(HTTPException) as exc_info:
                await admin_ops.reload_llm_pricing_catalog()
        finally:
            admin_ops.logger.remove(sink_id)

        joined = "\n".join(messages)
        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "Failed to reload pricing catalog"
        assert "Failed to reload pricing catalog" in joined
        assert "pricing reload exploded" not in joined
        assert "/private/" not in joined

    @pytest.mark.asyncio
    async def test_reload_chat_model_alias_caches_sanitizes_backend_error_log(self, monkeypatch):
        from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops

        def _raise_reload() -> None:
            raise RuntimeError("model alias reload exploded at /private/model_aliases.json")

        messages: list[str] = []
        sink_id = admin_ops.logger.add(lambda message: messages.append(str(message)), level="ERROR")
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.invalidate_model_alias_caches", _raise_reload)

        try:
            with pytest.raises(HTTPException) as exc_info:
                await admin_ops.reload_chat_model_alias_caches()
        finally:
            admin_ops.logger.remove(sink_id)

        joined = "\n".join(messages)
        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "Failed to reload chat model alias caches"
        assert "Failed to reload chat model alias caches" in joined
        assert "model alias reload exploded" not in joined
        assert "/private/" not in joined
