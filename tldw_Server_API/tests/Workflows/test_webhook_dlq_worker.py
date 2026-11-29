from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.services import workflows_webhook_dlq_service as dlq_mod


pytestmark = pytest.mark.integration


def test_host_allow_deny_logic(monkeypatch):


     # Global allow/deny lists
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "*.ok.test,allowed.example")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DENYLIST", "deny.test,*.blocked.tld")
    assert dlq_mod._host_allowed("https://foo.ok.test/h", "default") is True
    assert dlq_mod._host_allowed("https://allowed.example/h", "default") is True
    assert dlq_mod._host_allowed("https://deny.test/h", "default") is False
    assert dlq_mod._host_allowed("https://x.blocked.tld/h", "default") is False


def test_host_allowed_has_no_test_context_fallback(monkeypatch):
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "*.ok.test")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DENYLIST", "")
    monkeypatch.setenv("TEST_MODE", "y")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Security.egress.evaluate_url_policy",
        lambda *_args, **_kwargs: SimpleNamespace(allowed=False, reason="blocked"),
        raising=True,
    )

    assert dlq_mod._host_allowed("https://foo.ok.test/h", "default") is False


@pytest.mark.asyncio
async def test_dlq_worker_backoff_and_delivery(monkeypatch, tmp_path):
    # Use SQLite DB for worker loop; behavior is the same for DLQ table mechanics
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    # Enqueue a row due now
    db.enqueue_webhook_dlq(
        tenant_id="default",
        run_id="runX",
        url="https://post.test/hook",
        body={"ok": True},
        last_error="init",
    )

    # Force allow host
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "post.test")
    # Minimize loop interval
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC", "1")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_BATCH", "10")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_TIMEOUT_SEC", "1")

    # Monkeypatch list_webhook_dlq_due to pull from our db
    monkeypatch.setattr(dlq_mod, "create_workflows_database", lambda backend=None: db)
    monkeypatch.setattr(dlq_mod, "get_content_backend_instance", lambda: None)

    # Stub afetch behavior: first call fails, second succeeds
    class DummyResp:
        def __init__(self, status_code=200):
            self.status_code = status_code
            self.text = "ok"
        async def aclose(self):
            return None

    async def _fake_afetch(*, method, url, json=None, timeout=None, **kwargs):
        _fake_afetch.calls += 1
        if _fake_afetch.calls == 1:
            return DummyResp(500)
        return DummyResp(200)
    _fake_afetch.calls = 0
    monkeypatch.setattr(dlq_mod, "afetch", _fake_afetch)
    # Fix backoff to 1 second to make assertion deterministic
    monkeypatch.setattr(dlq_mod, "_compute_next_backoff", lambda attempts: 1)

    # Run worker for a couple of cycles
    stop = asyncio.Event()
    task = asyncio.create_task(dlq_mod.run_workflows_webhook_dlq_worker(stop))
    # Allow first cycle
    await asyncio.sleep(0.2)
    # Fetch row and assert attempts incremented and next_attempt_at set
    rows = db.list_webhook_dlq_due(limit=10)
    if rows:
        r = rows[0]
        assert int(r.get("attempts", 0)) >= 1
    # Allow second cycle to deliver and delete
    await asyncio.sleep(1.2)
    stop.set()
    try:
        await asyncio.wait_for(task, timeout=2)
    except asyncio.TimeoutError:
        task.cancel()
    # Ensure DLQ is drained after successful retry
    rows2 = db.list_webhook_dlq_due(limit=10)
    assert not rows2, f"Expected DLQ to be empty, found: {rows2}"


@pytest.mark.asyncio
async def test_dlq_worker_stops_retrying_after_max_attempts(monkeypatch, tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    db.enqueue_webhook_dlq(
        tenant_id="default",
        run_id="run-max-attempts",
        url="https://post.test/hook",
        body={"ok": True},
        last_error="init",
    )
    rows = db.list_webhook_dlq_all(limit=10)
    assert rows, "expected DLQ seed row"
    dlq_id = rows[0]["id"]
    db.update_webhook_dlq_failure(
        dlq_id=dlq_id,
        last_error="retryable",
        next_attempt_at_iso=None,
        attempts=1,
    )

    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "post.test")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC", "1")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_BATCH", "10")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_TIMEOUT_SEC", "1")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_MAX_ATTEMPTS", "1")

    monkeypatch.setattr(dlq_mod, "create_workflows_database", lambda backend=None: db)
    monkeypatch.setattr(dlq_mod, "get_content_backend_instance", lambda: None)

    calls = {"count": 0}

    async def _fake_afetch(*args, **kwargs):  # noqa: ANN003
        calls["count"] += 1
        raise AssertionError("delivery should not be attempted after max attempts")

    monkeypatch.setattr(dlq_mod, "afetch", _fake_afetch)

    stop = asyncio.Event()
    task = asyncio.create_task(dlq_mod.run_workflows_webhook_dlq_worker(stop))
    await asyncio.sleep(0.2)
    stop.set()
    try:
        await asyncio.wait_for(task, timeout=2)
    except asyncio.TimeoutError:
        task.cancel()

    assert calls["count"] == 0
    due_rows = db.list_webhook_dlq_due(limit=10)
    assert not due_rows
    all_rows = db.list_webhook_dlq_all(limit=10)
    assert all_rows
    assert "max_attempts" in str(all_rows[0].get("last_error", "")).lower()


def test_dlq_retry_written_in_iso_t_form_is_due_once_its_time_passes(tmp_path):
    """The worker writes next_attempt_at via isoformat() ('T' separator); SQLite's
    datetime('now') uses a space. Compared as text, a retry scheduled earlier today
    never looked due until the date rolled over."""
    import datetime as _dt

    db = WorkflowsDatabase(str(tmp_path / "wf_dlq_due.db"))
    db.enqueue_webhook_dlq(tenant_id="default", run_id="r1", url="https://example.com/hook", body={})
    dlq_id = db.list_webhook_dlq_due(limit=10)[0]["id"]
    past = (_dt.datetime.utcnow() - _dt.timedelta(seconds=5)).isoformat()
    db.update_webhook_dlq_failure(dlq_id=dlq_id, last_error="boom", next_attempt_at_iso=past, attempts=1)

    assert [row["id"] for row in db.list_webhook_dlq_due(limit=10)] == [dlq_id]


@pytest.fixture
def dlq_env(monkeypatch, tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "post.test")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC", "1")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_BATCH", "10")
    monkeypatch.setattr(dlq_mod, "create_workflows_database", lambda backend=None: db)
    monkeypatch.setattr(dlq_mod, "get_content_backend_instance", lambda: None)
    stop = asyncio.Event()
    urls: list[str] = []

    async def _noop():
        return None

    async def _fake_afetch(*, method, url, **kwargs):
        urls.append(url)
        if url.endswith("hook-8"):
            stop.set()
        return SimpleNamespace(status_code=200, text="ok", aclose=_noop)

    monkeypatch.setattr(dlq_mod, "afetch", _fake_afetch)
    return SimpleNamespace(db=db, stop=stop, urls=urls)


@pytest.mark.asyncio
async def test_dlq_defers_a_blocked_owners_row_without_spending_an_attempt(dlq_env, monkeypatch) -> None:
    for run_id, owner in (("r7", "7"), ("r8", "8")):
        dlq_env.db.create_run(run_id=run_id, tenant_id="default", user_id=owner, inputs={})
        dlq_env.db.enqueue_webhook_dlq(
            tenant_id="default", run_id=run_id, url=f"https://post.test/hook-{owner}", body={}, last_error="init",
        )
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    await asyncio.wait_for(dlq_mod.run_workflows_webhook_dlq_worker(dlq_env.stop), 5)  # ends on the "8" delivery
    assert dlq_env.urls == ["https://post.test/hook-8"]
    [row] = [r for r in dlq_env.db.list_webhook_dlq_all() if r["run_id"] == "r7"]
    assert int(row["attempts"]) == 0 and datetime.fromisoformat(row["next_attempt_at"]) > datetime.now(timezone.utc)


@pytest.mark.asyncio
async def test_dlq_survives_a_failed_run_lookup(dlq_env, monkeypatch) -> None:
    for run_id, owner in (("r7", "7"), ("r8", "8")):
        dlq_env.db.create_run(run_id=run_id, tenant_id="default", user_id=owner, inputs={})
        dlq_env.db.enqueue_webhook_dlq(
            tenant_id="default", run_id=run_id, url=f"https://post.test/hook-{owner}", body={}, last_error="init",
        )
    real_get_run = dlq_env.db.get_run

    def _get_run(run_id):
        if run_id == "r7":
            raise sqlite3.OperationalError("database is locked")
        return real_get_run(run_id)

    monkeypatch.setattr(dlq_env.db, "get_run", _get_run)
    await asyncio.wait_for(dlq_mod.run_workflows_webhook_dlq_worker(dlq_env.stop), 5)
    assert dlq_env.urls == ["https://post.test/hook-7", "https://post.test/hook-8"]
    assert dlq_env.db.list_webhook_dlq_all() == []
