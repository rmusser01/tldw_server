"""Exercise the real schedule store, runtime registration, and report delivery boundary."""

import asyncio
import smtplib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ import compliance_stats, email_service
from tldw_Server_API.app.services import admin_system_ops_service as store
from tldw_Server_API.app.services import compliance_reports as reports


@pytest.fixture
def delivery(monkeypatch, tmp_path):
    clock = [datetime(2028, 1, 31, 9, tzinfo=timezone.utc)]
    mail = AsyncMock()
    mail.send_email.return_value = True
    mail.provider = "smtp"
    monkeypatch.setattr(store, "_STORE_PATH", tmp_path / "ops.json")
    monkeypatch.setattr(store, "_now_iso", lambda: clock[0].isoformat())
    monkeypatch.setattr(email_service, "get_email_service", lambda: mail)
    monkeypatch.setattr(compliance_stats, "read_posture", AsyncMock(return_value={"overall_score": None}))
    return clock, mail


@pytest.mark.asyncio
async def test_restarted_scheduler_processes_each_due_interval_once(delivery, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import retention_policies
    from tldw_Server_API.app.services.authnz_scheduler import AuthNZScheduler

    clock, mail = delivery
    monkeypatch.setattr(retention_policies, "apply_retention_overrides", AsyncMock())
    enabled = store.create_report_schedule(frequency="monthly", recipients=["active@example.test"])
    store.create_report_schedule(frequency="daily", recipients=["paused@example.test"], enabled=False)
    for day in (datetime(2028, 2, 28, 9, tzinfo=timezone.utc),
                datetime(2028, 2, 29, 9, tzinfo=timezone.utc),
                datetime(2028, 3, 31, 9, tzinfo=timezone.utc)):
        clock[0] = day
        worker = AuthNZScheduler()
        await worker.start()
        try:
            job = worker.scheduler.get_job("compliance_report_delivery")
            assert job is not None
            await asyncio.gather(job.func(), job.func())
        finally:
            await worker.stop()
    assert [call.kwargs["to_email"] for call in mail.send_email.await_args_list] == ["active@example.test"] * 2
    saved = next(s for s in store.list_report_schedules() if s["id"] == enabled["id"])
    assert saved["last_sent_at"] == clock[0].isoformat()
    assert saved["next_run_at"].startswith("2028-04-30")
    assert saved["last_delivery"]["recipients"] == {"active@example.test": "sent"}


@pytest.mark.asyncio
async def test_manual_results_and_only_failed_recipient_retried(delivery):
    clock, mail = delivery
    addresses = ["yes@example.test", "no@example.test"]
    schedule = store.create_report_schedule(frequency="weekly", recipients=addresses, report_format="json")
    mail.send_email.side_effect = [False, False, True, False, True]
    result = await reports.send_compliance_report(schedule["id"])
    assert result["sent_count"] == 0 and len(result["errors"]) == 2
    assert store.list_report_schedules()[0]["last_sent_at"] is None
    clock[0] += timedelta(hours=1)
    await reports.send_compliance_report(schedule["id"])
    assert store.list_report_schedules()[0]["last_delivery"]["recipients"] == dict(zip(addresses, ("sent", "failed")))
    clock[0] += timedelta(hours=1)
    retry = await reports.send_compliance_report(schedule["id"], retry_failed=True)
    assert (retry["sent_count"], retry["total_recipients"]) == (1, 1)
    assert [call.kwargs["to_email"] for call in mail.send_email.await_args_list] == addresses * 2 + [addresses[1]]
    assert store.list_report_schedules()[0]["last_sent_at"] == clock[0].isoformat()
    assert store.list_report_schedules()[0]["last_delivery"]["recipients"] == dict.fromkeys(addresses, "sent")
    assert mail.send_email.await_args_list[-1].kwargs["text_body"] == mail.send_email.await_args_list[-3].kwargs["text_body"]


@pytest.mark.asyncio
async def test_restart_continues_unsent_recipients_without_replaying_uncertain_mail(delivery):
    clock, mail = delivery
    schedule = store.create_report_schedule(frequency="daily", recipients=["first@example.test", "next@example.test"])
    clock[0] += timedelta(days=1)
    mail.send_email.side_effect = [asyncio.CancelledError(), True]
    with pytest.raises(asyncio.CancelledError):
        await reports.dispatch_due_reports()
    clock[0] += timedelta(hours=1)
    await reports.dispatch_due_reports()
    assert [call.kwargs["to_email"] for call in mail.send_email.await_args_list] == schedule["recipients"]
    assert store.list_report_schedules()[0]["last_delivery"]["recipients"] == {
        "first@example.test": "unconfirmed", "next@example.test": "sent"
    }


@pytest.mark.asyncio
async def test_all_fail_after_success_does_not_advance_last_success_and_mock_is_labeled(delivery):
    clock, mail = delivery
    schedule = store.create_report_schedule(frequency="weekly", recipients=["admin@example.test"])
    await reports.send_compliance_report(schedule["id"])
    last_success = clock[0].isoformat()
    clock[0] += timedelta(days=1)
    mail.send_email.return_value = False
    await reports.send_compliance_report(schedule["id"])
    assert store.list_report_schedules()[0]["last_sent_at"] == last_success
    mail.provider = "mock"
    mail.send_email.return_value = True
    result = await reports.send_compliance_report(schedule["id"])
    assert result["sent_count"] == 0 and result["simulated_count"] == 1
    saved = store.list_report_schedules()[0]
    assert saved["last_sent_at"] == last_success
    assert saved["last_delivery"]["recipients"] == {"admin@example.test": "simulated"}


@pytest.mark.asyncio
async def test_legacy_schedules_coalesce_missed_intervals_and_pause_resets_due(delivery):
    clock, mail = delivery
    schedule = store.create_report_schedule(frequency="weekly", recipients=["admin@example.test"])
    with store._locked_store(write=True) as data:
        legacy = data["compliance_report_schedules"][0]
        legacy.pop("next_run_at")
        legacy.pop("last_delivery")
        legacy.pop("_month_day")
    assert store.list_report_schedules()[0]["next_run_at"].startswith("2028-02-07")
    clock[0] += timedelta(days=30)
    await reports.dispatch_due_reports()
    await reports.dispatch_due_reports()
    assert mail.send_email.await_count == 1
    assert store.list_report_schedules()[0]["next_run_at"].startswith("2028-03-06")
    store.update_report_schedule(schedule_id=schedule["id"], enabled=False)
    clock[0] += timedelta(days=20)
    await reports.dispatch_due_reports()
    next_run = store.update_report_schedule(schedule_id=schedule["id"], enabled=True)["next_run_at"]
    assert next_run == (clock[0] + timedelta(days=7)).isoformat()
    assert mail.send_email.await_count == 1


@pytest.fixture
def admin_app():
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    app = FastAPI()
    app.include_router(admin_ops.router)
    app.dependency_overrides[admin_ops.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, subject="user:1", roles=["admin"], is_admin=True,
    )
    return app


def test_mounted_manual_send_uses_persisted_results_and_requires_platform_admin(delivery, admin_app):
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    _, mail = delivery
    mail.send_email.return_value = False
    with TestClient(admin_app) as client:
        created = client.post("/compliance/report-schedules", json={
            "frequency": "daily", "recipients": ["admin@example.test"],
        }).json()
        path = f"/compliance/report-schedules/{created['id']}/send-now"
        assert client.post(path).json()["sent_count"] == 0
        saved = client.get("/compliance/report-schedules").json()["items"][0]
        assert saved["last_sent_at"] is None and saved["last_delivery"]["recipients"]["admin@example.test"] == "failed"
        mail.send_email.return_value = True
        assert client.post(path + "?retry_failed=true").json()["sent_count"] == 1
        assert client.post(path + "?retry_failed=true").status_code == 409
        admin_app.dependency_overrides[admin_ops.get_auth_principal] = lambda: AuthPrincipal(
            kind="user", user_id=2, subject="user:2", roles=["member"],
        )
        assert client.post(path).status_code == 403

@pytest.fixture
def smtp_handoffs(delivery, monkeypatch):
    """Use the real SMTP adapter with deterministic replies at submission and QUIT."""
    monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
    mail = email_service.EmailService()
    mail.smtp_use_tls = False
    mail.smtp_username = ""
    calls = []

    @contextmanager
    def connect(*args, **kwargs):
        recipient = None

        def submit(message):
            nonlocal recipient
            recipient = message["To"]
            calls.append(recipient)
            if recipient.startswith("refused"):
                raise smtplib.SMTPRecipientsRefused({recipient: (550, b"rejected")})
            if recipient.startswith("uncertain"):
                raise smtplib.SMTPServerDisconnected("connection lost awaiting acknowledgement")
            return {}

        yield SimpleNamespace(send_message=submit)
        if recipient and recipient.startswith("accepted"):
            raise smtplib.SMTPResponseException(421, b"QUIT unavailable")

    monkeypatch.setattr(smtplib, "SMTP", connect)
    monkeypatch.setattr(email_service, "get_email_service", lambda: mail)
    return mail, calls


@pytest.mark.asyncio
async def test_report_retry_uses_confirmed_smtp_rejections_only(smtp_handoffs):
    _, calls = smtp_handoffs
    recipients = ["accepted@example.test", "refused@example.test", "uncertain@example.test"]
    schedule = store.create_report_schedule(frequency="daily", recipients=recipients)
    first = await reports.send_compliance_report(schedule["id"])
    assert first["sent_count"] == 1
    assert store.list_report_schedules()[0]["last_delivery"]["recipients"] == dict(
        zip(recipients, ["sent", "failed", "unconfirmed"], strict=True)
    )
    await reports.send_compliance_report(schedule["id"], retry_failed=True)
    assert calls == recipients + ["refused@example.test"]


@pytest.mark.asyncio
async def test_incident_replay_and_retry_respect_smtp_handoff(smtp_handoffs):
    _, calls = smtp_handoffs
    incident = await store.create_incident(
        title="Fixture", severity="high", status="investigating", summary="Fixture incident", tags=[], actor="operator",
    )
    recipients = ["accepted@example.test", "refused@example.test", "uncertain@example.test"]
    command = {
        "incident_id": incident["id"], "actor_id": 7, "recipients": recipients,
        "idempotency_key": "smtp-handoff-fixture-original",
    }
    initial = await store.notify_incident_stakeholders(**command)
    assert [item["status"] for item in initial["notifications"]] == ["sent", "failed", "unknown"]
    replay = await store.notify_incident_stakeholders(**command)
    assert replay["notifications"] == initial["notifications"]
    retry_recipients = [item["email"] for item in replay["notifications"] if item["status"] == "failed"]
    retry = {**command, "recipients": retry_recipients, "idempotency_key": "smtp-handoff-fixture-retry"}
    await store.notify_incident_stakeholders(**retry)
    assert calls == recipients + ["refused@example.test"]
    timeline = store.get_incident(incident_id=incident["id"])["timeline"]
    assert [event["message"] for event in timeline if "1 unknown" in event["message"]] == [
        "Stakeholder delivery: 1 sent, 1 failed, 1 unknown"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("recipient", "accepted"), [
    ("refused@example.test", False), ("accepted@example.test", True), ("uncertain@example.test", False),
])
async def test_ordinary_email_call_retains_boolean_result(smtp_handoffs, recipient, accepted):
    mail, _ = smtp_handoffs
    assert await mail.send_email(to_email=recipient, subject="Fixture", html_body="<p>Test</p>") is accepted
    entries, total = store.list_email_deliveries()
    assert total == 1 and entries[0]["recipient"] == recipient


def test_send_now_logs_each_smtp_handoff_once(admin_app, smtp_handoffs, delivery):
    clock, _ = delivery
    _, calls = smtp_handoffs
    recipients = ["accepted@example.test", "refused@example.test", "uncertain@example.test"]
    schedules = "/compliance/report-schedules"
    with TestClient(admin_app) as client:
        created = client.post(schedules, json={"frequency": "daily", "recipients": recipients}).json()
        path = f"{schedules}/{created['id']}/send-now"
        first = client.post(path).json()
        assert first["sent_count"] == 1 and first["total_recipients"] == 3
        assert first["errors"] == ["refused@example.test: failed", "uncertain@example.test: unconfirmed"]
        last_success = clock[0].isoformat()
        clock[0] += timedelta(hours=1)
        retry = client.post(path + "?retry_failed=true").json()
        assert retry["sent_count"] == 0 and retry["errors"] == ["refused@example.test: failed"]
        assert client.get(schedules).json()["items"][0]["last_sent_at"] == last_success
        log = client.get("/email/deliveries").json()
        assert calls == recipients + [recipients[1]]
        assert log["total"] == len(calls)
        assert [(row["recipient"], row["status"], row["template"]) for row in reversed(log["items"])] == [
            (recipient, status, "compliance_report")
            for recipient, status in zip(calls, ["sent", "failed", "unconfirmed", "failed"], strict=True)
        ]


def test_service_unavailable_does_not_create_a_delivery_attempt(admin_app, delivery, monkeypatch):
    def unavailable():
        raise RuntimeError("Mail provider unavailable")

    monkeypatch.setattr(email_service, "get_email_service", unavailable)
    schedule = store.create_report_schedule(frequency="daily", recipients=["admin@example.test"])
    with TestClient(admin_app) as client:
        result = client.post(f"/compliance/report-schedules/{schedule['id']}/send-now").json()
        assert client.get("/email/deliveries").json()["total"] == 0
    assert result["sent_count"] == 0 and result["errors"] == ["admin@example.test: failed"]
    assert store.list_report_schedules()[0]["last_sent_at"] is None


def test_mock_mailbox_failure_records_one_failed_attempt(admin_app, delivery, monkeypatch, tmp_path):
    monkeypatch.setenv("EMAIL_PROVIDER", "mock")
    monkeypatch.setenv("EMAIL_MOCK_OUTPUT", "file")
    monkeypatch.setenv("EMAIL_MOCK_FILE_PATH", str(tmp_path))
    mail = email_service.EmailService()
    mail.mock_file_path = tmp_path / "unavailable"
    monkeypatch.setattr(email_service, "get_email_service", lambda: mail)
    schedule = store.create_report_schedule(frequency="daily", recipients=["admin@example.test"])
    with TestClient(admin_app) as client:
        result = client.post(f"/compliance/report-schedules/{schedule['id']}/send-now").json()
        log = client.get("/email/deliveries").json()
    assert log["total"] == 1
    entry = log["items"][0]
    assert (entry["recipient"], entry["status"]) == ("admin@example.test", "failed")
    assert entry["error"] and str(tmp_path) not in entry["error"]
    assert result["sent_count"] == 0 and result["errors"] == ["admin@example.test: failed"]
    assert store.list_report_schedules()[0]["last_sent_at"] is None


@pytest.mark.asyncio
async def test_recipient_edit_during_scheduled_send_applies_to_next_interval(delivery):
    clock, mail = delivery
    first, removed, added = ("first@example.test", "removed@example.test", "added@example.test")
    schedule = store.create_report_schedule(frequency="daily", recipients=[first, removed])

    def edit_after_claim(**_kwargs):
        store.update_report_schedule(schedule_id=schedule["id"], recipients=[first, added])
        return True

    mail.send_email.side_effect = edit_after_claim
    clock[0] += timedelta(days=1)
    await reports.dispatch_due_reports()
    mail.send_email.side_effect = None
    await reports.dispatch_due_reports()
    assert [call.kwargs["to_email"] for call in mail.send_email.await_args_list] == [first]
    saved = store.list_report_schedules()[0]
    assert saved["last_delivery"]["recipients"] == {first: "sent", removed: "skipped"}
    clock[0] += timedelta(days=1)
    await reports.dispatch_due_reports()
    assert [call.kwargs["to_email"] for call in mail.send_email.await_args_list] == [first, first, added]
