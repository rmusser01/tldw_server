"""Worker reload incidents use only operational labels and survive store outages."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from loguru import logger

from tldw_Server_API.app.api.v1.schemas.moderation_schemas import ModerationReviewItem
from tldw_Server_API.app.core.DB_Management.Moderation_Review_DB import ModerationReviewStore

pytestmark = pytest.mark.unit
FAILURE = ("user_overrides", "invalid", "retained")
LEGACY = ("blocklist", "legacy", "legacy")


@pytest.fixture
def review(tmp_path, monkeypatch):
    path = tmp_path / "review.db"
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(path))
    monkeypatch.setenv("MODERATION_REVIEW_CAPTURE_ENABLED", "false")
    lines = []
    sink = logger.add(lines.append, format="{level} {message}")
    try:
        yield path, lines
    finally:
        logger.remove(sink)


def test_prepare_empty_store_and_deduplicate_across_workers(review, monkeypatch):
    from tldw_Server_API.app.core.Moderation.worker_incidents import WorkerIncidents

    path, lines = review
    now = [300.0]
    workers = [WorkerIncidents(wall_clock=lambda: now[0]) for _ in range(2)]
    for worker in workers:
        worker.prepare()
    store = ModerationReviewStore(path, busy_timeout_ms=250)
    assert store.list_items()["total"] == 0
    writes = []
    original = ModerationReviewStore.upsert_item

    def capture(self, payload):
        writes.append((self.busy_timeout_ms, payload))
        return original(self, payload)

    monkeypatch.setattr(ModerationReviewStore, "upsert_item", capture)
    for worker in workers:
        worker.report(*FAILURE)
        worker.report(*FAILURE)
    worker.recover()
    worker.recover()
    worker.report(*FAILURE)
    assert len(writes) == 3
    assert sum("recovered" in line for line in lines) == 1
    timeout, payload = writes[0]
    assert timeout == 250
    assert (
        payload["idempotency_key"] == hashlib.sha256(b"worker-policy-v1:user_overrides:invalid:retained:1").hexdigest()
    )
    assert payload["context"] == {
        "operation": "worker_policy_reload",
        "kind": "user_overrides",
        "reason": "invalid",
        "disposition": "retained",
    }
    assert payload["matches"] == [] and payload["effective_policy"] == {}
    assert payload["safe_fields"] == dict.fromkeys(("excerpt", "context", "effective_policy", "matches"), True)
    [row] = store.list_items()["items"]
    item = ModerationReviewItem.model_validate(row)
    assert (item.phase, item.source_type, item.category) == (
        "unspecified",
        "moderation_engine",
        "moderation_engine_failure",
    )
    assert (item.severity, item.status, item.recommended_action) == ("high", "needs_review", "escalate")
    now[0] += 300
    worker.report(*FAILURE)
    assert len(writes) == 3
    worker.recover()
    worker.report(*FAILURE)
    assert store.list_items()["total"] == 2


def test_prepare_outage_retries_without_disclosing_labels(review, monkeypatch):
    from tldw_Server_API.app.core.Moderation import worker_incidents as incidents

    path, lines = review
    now = [0.0]
    worker = incidents.WorkerIncidents(clock=lambda: now[0])
    attempts = []

    def unavailable(**kwargs):
        attempts.append(kwargs)
        raise OSError("PRIVATE_PATH")

    with monkeypatch.context() as patch:
        patch.setattr(incidents, "ModerationReviewStore", unavailable)
        worker.prepare()
        now[0] = 59.99
        worker.prepare()
        worker.report("PRIVATE_PATH", "PRIVATE_PATH", "PRIVATE_PATH")
    assert attempts == [{}]
    assert sum("ERROR" in line for line in lines) == 1
    now[0] = 60
    worker.report("PRIVATE_PATH", "PRIVATE_PATH", "PRIVATE_PATH")
    [row] = ModerationReviewStore(path, busy_timeout_ms=250).list_items()["items"]
    assert row["context"] == {
        "operation": "worker_policy_reload",
        "kind": "config",
        "reason": "internal",
        "disposition": "unavailable",
    }
    assert b"PRIVATE_PATH" not in path.read_bytes()
    assert "PRIVATE_PATH" not in "".join(lines)


def test_legacy_write_retry_and_changed_episode(review, monkeypatch):
    from tldw_Server_API.app.core.Moderation.worker_incidents import WorkerIncidents

    path, lines = review
    now = [0.0]
    worker = WorkerIncidents(clock=lambda: now[0])
    worker.prepare()
    calls = []

    def fail(self, payload):
        calls.append(payload)
        raise RuntimeError("PRIVATE_PATH")

    with monkeypatch.context() as patch:
        patch.setattr(ModerationReviewStore, "upsert_item", fail)
        worker.report(*LEGACY)
        now[0] = 59.99
        worker.report(*LEGACY)
    assert len(calls) == 1
    assert sum("WARNING" in line for line in lines) == 1
    assert sum("ERROR" in line for line in lines) == 1
    assert "PRIVATE_PATH" not in "".join(lines)
    now[0] = 60
    worker.report(*LEGACY)
    worker.report("runtime_overrides", "unstable", "retained")
    worker.report("runtime_overrides", "unstable", "unavailable")
    assert ModerationReviewStore(path).list_items()["total"] == 3


@pytest.mark.parametrize("first_fails", [False, True])
def test_stale_completion_cannot_change_recurrence_retry(review, monkeypatch, first_fails):
    from tldw_Server_API.app.core.Moderation.worker_incidents import WorkerIncidents

    now = [0.0]
    worker = WorkerIncidents(clock=lambda: now[0])
    worker.prepare()
    entered, release = threading.Event(), threading.Event()
    calls = []

    def write(self, payload):
        calls.append(payload)
        if len(calls) == 1:
            entered.set()
            release.wait(3)
            if first_fails:
                raise OSError
        elif len(calls) == 2 and not first_fails:
            raise OSError

    monkeypatch.setattr(ModerationReviewStore, "upsert_item", write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(worker.report, *FAILURE)
        try:
            assert entered.wait(2)
            worker.report(*FAILURE)
            assert len(calls) == 1
            worker.recover()
            worker.report(*FAILURE)
            assert len(calls) == 2 and not first.done()
        finally:
            release.set()
        first.result()
    now[0] = 60
    worker.report(*FAILURE)
    assert len(calls) == (2 if first_fails else 3)
