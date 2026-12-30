from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
import psycopg_pool
import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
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
async def test_dlq_worker_backoff_and_delivery(monkeypatch, workflows_dual_backend_db):
    _, db = workflows_dual_backend_db
    db.enqueue_webhook_dlq(tenant_id="default", run_id="runX", url="https://post.test/hook", body={"ok": True})
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "post.test")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC", "1")
    monkeypatch.setattr(dlq_mod, "create_workflows_database", lambda backend=None: db)
    monkeypatch.setattr(dlq_mod, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(dlq_mod, "_compute_next_backoff", lambda attempts: 1)
    sent_at = []
    stop = asyncio.Event()

    async def receive(**kwargs):
        sent_at.append(asyncio.get_running_loop().time())
        if len(sent_at) == 2:
            stop.set()
        return SimpleNamespace(status_code=503 if len(sent_at) == 1 else 204, text="local response")

    monkeypatch.setattr(dlq_mod, "afetch", receive)
    await asyncio.wait_for(dlq_mod.run_workflows_webhook_dlq_worker(stop), timeout=5)
    assert len(sent_at) == 2  # nosec B101 -- the retry must reach the receiver.
    assert sent_at[1] - sent_at[0] >= 1  # nosec B101 -- the configured delay elapsed.
    assert db.list_webhook_dlq_all() == []  # nosec B101 -- successful delivery removed the stored row.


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        DatabaseError("PostgreSQL query execution failed"),  # what the backend raises for a failed query
        psycopg_pool.PoolTimeout("couldn't get a connection after 30.00 sec"),  # a driver error, raised unwrapped
    ],
)
async def test_dlq_worker_goes_on_after_a_failed_fetch(dlq_env, monkeypatch, error) -> None:
    """A database error in one pass is logged and the next pass delivers (TASK-15894)."""
    dlq_env.db.create_run(run_id="r8", tenant_id="default", user_id="8", inputs={})
    dlq_env.db.enqueue_webhook_dlq(
        tenant_id="default", run_id="r8", url="https://post.test/hook-8", body={}, last_error="init",
    )
    real_due = dlq_env.db.list_webhook_dlq_due
    failed = []

    def _due(**kwargs):
        if not failed:
            failed.append(True)
            raise error
        return real_due(**kwargs)

    monkeypatch.setattr(dlq_env.db, "list_webhook_dlq_due", _due)
    messages = []
    sink_id = dlq_mod.logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        await asyncio.wait_for(dlq_mod.run_workflows_webhook_dlq_worker(dlq_env.stop), 5)
    finally:
        dlq_mod.logger.remove(sink_id)
    assert [m for m in messages if "DLQ fetch failed" in m] != []
    assert dlq_env.urls == ["https://post.test/hook-8"]
    assert dlq_env.db.list_webhook_dlq_all() == []
