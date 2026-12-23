from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.reminders import router as reminders_router
from tldw_Server_API.app.core.AuthNZ.permissions import TASKS_CONTROL, TASKS_READ
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings

pytestmark = pytest.mark.unit


@pytest.fixture()
def reminders_app(monkeypatch, tmp_path):
    base_dir = tmp_path / "test_reminders_api"
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    app = FastAPI()
    app.include_router(reminders_router, prefix="/api/v1")

    async def override_user():
        return User(id=880, username="reminder-user", email=None, is_active=True)

    async def override_principal():
        return AuthPrincipal(
            kind="user",
            user_id=880,
            roles=[],
            permissions=[TASKS_READ, TASKS_CONTROL],
            is_admin=False,
        )

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_auth_principal] = override_principal
    try:
        yield app
    finally:
        app.dependency_overrides.clear()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_create_list_get_patch_delete_task(reminders_app):
    with TestClient(reminders_app) as client:
        create_payload = {
            "title": "Review investigation notes",
            "body": "Continue analysis",
            "schedule_kind": "one_time",
            "run_at": "2026-03-01T10:00:00+00:00",
            "enabled": True,
        }
        r = client.post("/api/v1/tasks", json=create_payload)
        assert r.status_code == 201, r.text
        task = r.json()
        task_id = task["id"]
        assert task["title"] == create_payload["title"]

        r = client.get("/api/v1/tasks")
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["total"] >= 1
        assert any(item["id"] == task_id for item in data["items"])

        r = client.get(f"/api/v1/tasks/{task_id}")
        assert r.status_code == 200, r.text
        assert r.json()["id"] == task_id

        r = client.patch(f"/api/v1/tasks/{task_id}", json={"enabled": False, "title": "Updated title"})
        assert r.status_code == 200, r.text
        patched = r.json()
        assert patched["enabled"] is False
        assert patched["title"] == "Updated title"

        r = client.delete(f"/api/v1/tasks/{task_id}")
        assert r.status_code == 200, r.text
        assert r.json()["deleted"] is True


def test_task_mutations_notify_scheduler(reminders_app, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import reminders as reminders_endpoint

    reconcile_calls: list[tuple[str, int]] = []
    unschedule_calls: list[str] = []

    class _FakeScheduler:
        async def reconcile_task(self, *, task_id: str, user_id: int) -> None:
            reconcile_calls.append((task_id, user_id))

        async def unschedule_task(self, *, task_id: str) -> None:
            unschedule_calls.append(task_id)

    scheduler = _FakeScheduler()
    monkeypatch.setattr("tldw_Server_API.app.services.reminders_scheduler.get_reminders_scheduler", lambda: scheduler, raising=False)

    with TestClient(reminders_app) as client:
        create_payload = {
            "title": "Scheduler sync",
            "body": "Ensure immediate reconcile",
            "schedule_kind": "one_time",
            "run_at": "2026-03-01T10:00:00+00:00",
            "enabled": True,
        }
        create_response = client.post("/api/v1/tasks", json=create_payload)
        assert create_response.status_code == 201, create_response.text
        task_id = create_response.json()["id"]

        patch_response = client.patch(f"/api/v1/tasks/{task_id}", json={"enabled": False})
        assert patch_response.status_code == 200, patch_response.text

        delete_response = client.delete(f"/api/v1/tasks/{task_id}")
        assert delete_response.status_code == 200, delete_response.text

    assert reconcile_calls == [(task_id, 880), (task_id, 880)]
    assert unschedule_calls == [task_id]


def test_patch_task_rejects_scheduler_managed_fields(reminders_app):
    with TestClient(reminders_app) as client:
        create_payload = {
            "title": "Invalid patch target",
            "schedule_kind": "one_time",
            "run_at": "2026-03-01T10:00:00+00:00",
            "enabled": True,
        }
        create_response = client.post("/api/v1/tasks", json=create_payload)
        assert create_response.status_code == 201, create_response.text
        task_id = create_response.json()["id"]

        patch_response = client.patch(
            f"/api/v1/tasks/{task_id}",
            json={"last_status": "queued", "next_run_at": "2026-03-01T11:00:00+00:00"},
        )
        assert patch_response.status_code == 422, patch_response.text


def test_task_mutations_log_scheduler_sync_failures(reminders_app, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import reminders as reminders_endpoint

    warning_calls: list[tuple[str, tuple[object, ...]]] = []

    class _FakeLogger:
        def warning(self, message: str, *args: object, **_kwargs: object) -> None:
            warning_calls.append((message, args))

    class _FailingScheduler:
        async def reconcile_task(self, *, task_id: str, user_id: int) -> None:
            raise RuntimeError(f"reconcile failed for {task_id}:{user_id} at /private/reminders.db")

        async def unschedule_task(self, *, task_id: str) -> None:
            raise RuntimeError(f"unschedule failed for {task_id} at /private/reminders.db")

    monkeypatch.setattr(reminders_endpoint, "logger", _FakeLogger(), raising=False)
    monkeypatch.setattr("tldw_Server_API.app.services.reminders_scheduler.get_reminders_scheduler", lambda: _FailingScheduler(), raising=False)

    with TestClient(reminders_app) as client:
        create_payload = {
            "title": "Scheduler failures are non-fatal",
            "schedule_kind": "one_time",
            "run_at": "2026-03-01T10:00:00+00:00",
            "enabled": True,
        }
        create_response = client.post("/api/v1/tasks", json=create_payload)
        assert create_response.status_code == 201, create_response.text
        task_id = create_response.json()["id"]

        patch_response = client.patch(f"/api/v1/tasks/{task_id}", json={"enabled": False})
        assert patch_response.status_code == 200, patch_response.text

        delete_response = client.delete(f"/api/v1/tasks/{task_id}")
        assert delete_response.status_code == 200, delete_response.text

    assert warning_calls == [
        ("reminders endpoint reconcile_task failed", ()),
        ("reminders endpoint reconcile_task failed", ()),
        ("reminders endpoint unschedule_task failed", ()),
    ]
    rendered_logs = repr(warning_calls)
    assert task_id not in rendered_logs
    assert "880" not in rendered_logs
    assert "/private/" not in rendered_logs
    assert "failed for" not in rendered_logs


@pytest.fixture()
def live_reminders(reminders_app, monkeypatch, tmp_path):
    """Mount both reminder routes against real per-user SQLite and a paused APS scheduler."""
    from tldw_Server_API.app.api.v1.endpoints.scheduled_tasks_control_plane import router as control_router
    from tldw_Server_API.app.services import reminders_scheduler, scheduled_tasks_control_plane_service
    from tldw_Server_API.app.services.recurring_schedule_inventory import ScheduleStoreInventory

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("REMINDERS_SCHEDULER_TZ", "America/New_York")
    scheduler = reminders_scheduler._RemindersScheduler()
    monkeypatch.setattr(reminders_scheduler, "local_schedule_stores", lambda _: ScheduleStoreInventory(set()))
    monkeypatch.setattr(reminders_scheduler, "get_reminders_scheduler", lambda: scheduler)
    monkeypatch.setattr(scheduled_tasks_control_plane_service, "get_reminders_scheduler", lambda: scheduler)
    reminders_app.include_router(control_router, prefix="/api/v1")
    with TestClient(reminders_app, raise_server_exceptions=False) as client:
        client.portal.call(scheduler.start)
        scheduler._aps.pause()
        try:
            yield client, scheduler._aps
        finally:
            client.portal.call(scheduler.stop)


_ONCE = {"title": "Remind me", "schedule_kind": "one_time", "run_at": "2099-05-01T09:00:00"}
_RECURRING = {"title": "Weekly", "schedule_kind": "recurring", "cron": "0 9 * * MON", "timezone": "Asia/Tokyo"}


@pytest.mark.parametrize("payload", [
    {**_ONCE, "run_at": "not-a-date"},
    {**_ONCE, "timezone": "Not/A_Timezone"},
    {**_RECURRING, "cron": "61 * * * *"},
    {**_RECURRING, "cron": "0 9 31 2 *"},
    {**_RECURRING, "timezone": "Not/A_Timezone"},
])
def test_unusable_create_never_stores_task_or_arms_timer(live_reminders, payload):
    client, aps = live_reminders
    response = client.post("/api/v1/tasks", json=payload)
    assert response.status_code == 422, response.text  # nosec B101
    assert client.get("/api/v1/tasks").json()["items"] == []  # nosec B101
    assert aps.get_jobs() == []  # nosec B101


@pytest.mark.parametrize("patch", [
    {"title": None}, {"enabled": None}, {"schedule_kind": None}, {"run_at": None},
    {"run_at": "not-a-date"}, {"timezone": "Not/A_Timezone"}, {"schedule_kind": "recurring"},
    {"schedule_kind": "recurring", "cron": "61 * * * *", "timezone": "UTC"},
])
def test_unusable_edit_preserves_complete_row_and_original_timer(live_reminders, patch):
    client, aps = live_reminders
    created = client.post("/api/v1/tasks", json=_ONCE)
    assert created.status_code == 201, created.text  # nosec B101
    previous = created.json()
    path = f"/api/v1/tasks/{previous['id']}"
    timer = aps.get_job(previous["id"])
    assert timer.next_run_time.isoformat() == "2099-05-01T09:00:00-04:00"  # nosec B101
    response = client.patch(path, json=patch)
    assert response.status_code == 422, response.text  # nosec B101
    assert client.get(path).json() == previous  # nosec B101
    assert aps.get_job(previous["id"]) is timer  # nosec B101


@pytest.mark.parametrize("workbench", [False, True])
def test_patch_returns_actual_timer_and_clears_it_on_disable(live_reminders, workbench):
    client, aps = live_reminders
    prefix = "/api/v1/scheduled-tasks/reminders" if workbench else "/api/v1/tasks"
    created = client.post(prefix, json=_ONCE)
    assert created.status_code == 201, created.text  # nosec B101
    raw_id = created.json()["id"].split(":")[-1]
    patch_path = f"{prefix}/{raw_id}"
    get_path = f"/api/v1/scheduled-tasks/reminder_task:{raw_id}" if workbench else patch_path
    rescheduled = client.patch(patch_path, json={"run_at": "2099-05-02T08:00:00+02:00"})
    assert rescheduled.status_code == 200, rescheduled.text  # nosec B101
    assert rescheduled.json()["next_run_at"] == "2099-05-02T08:00:00+02:00"  # nosec B101
    assert client.get(get_path).json()["next_run_at"] == rescheduled.json()["next_run_at"]  # nosec B101
    assert aps.get_job(raw_id).next_run_time.isoformat() == rescheduled.json()["next_run_at"]  # nosec B101
    switched = client.patch(patch_path, json={key: _RECURRING[key] for key in ("schedule_kind", "cron", "timezone")})
    assert switched.status_code == 200, switched.text  # nosec B101
    assert switched.json()["next_run_at"] == aps.get_job(raw_id).next_run_time.isoformat()  # nosec B101
    edited = client.patch(patch_path, json={"title": "Renamed"})
    assert edited.status_code == 200, edited.text  # nosec B101
    assert edited.json()["next_run_at"] == switched.json()["next_run_at"]  # nosec B101
    disabled = client.patch(patch_path, json={"enabled": False})
    assert disabled.status_code == 200, disabled.text  # nosec B101
    assert disabled.json()["next_run_at"] is None  # nosec B101
    assert client.get(get_path).json()["next_run_at"] is None  # nosec B101
    assert aps.get_job(raw_id) is None  # nosec B101


def test_legacy_invalid_reminder_can_be_disabled_and_repaired(live_reminders):
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

    client, aps = live_reminders
    db = CollectionsDatabase.for_user(user_id=880)
    try:
        # Older API versions accepted this row. Give it a stale next-run value, too.
        task_id = db.create_reminder_task(
            title="Legacy", body=None, schedule_kind="one_time", run_at="old date", cron=None, timezone="UTC",
        )
        db.update_reminder_task(task_id, {"next_run_at": "2099-01-01T09:00:00+00:00"})
        path = f"/api/v1/tasks/{task_id}"
        assert client.patch(path, json={"enabled": False, "run_at": "invalid"}).status_code == 422  # nosec B101
        disabled = client.patch(path, json={"enabled": False})
        assert disabled.status_code == 200, disabled.text  # nosec B101
        assert disabled.json()["next_run_at"] is None  # nosec B101
        assert aps.get_job(task_id) is None  # nosec B101
        assert client.patch(path, json={"enabled": True}).status_code == 422  # nosec B101

        new_time = "2099-06-05T10:15:00+00:00"
        repaired = client.patch(path, json={"enabled": True, "run_at": new_time})
        assert repaired.status_code == 200, repaired.text  # nosec B101
        assert client.get(path).json()["next_run_at"] == new_time  # nosec B101
        assert aps.get_job(task_id).next_run_time.isoformat() == new_time  # nosec B101
    finally:
        db.close()


def test_delayed_scheduler_write_keeps_disabled_reminder_unscheduled(live_reminders):
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

    client, _ = live_reminders
    task = client.post("/api/v1/tasks", json=_ONCE).json()
    path = f"/api/v1/tasks/{task['id']}"
    assert client.patch(path, json={"enabled": False}).status_code == 200  # nosec B101
    db = CollectionsDatabase.for_user(user_id=880)
    try:
        # A scheduler can finish reconciling an older snapshot after another worker disables it.
        db.update_reminder_task(task["id"], {"next_run_at": task["next_run_at"], "last_status": "queued"})
        saved = client.get(path).json()
        assert saved["next_run_at"] is None  # nosec B101
        assert saved["last_status"] == "queued"  # nosec B101
    finally:
        db.close()
