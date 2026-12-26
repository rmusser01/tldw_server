"""Exercise assignment order and transaction boundaries through both Media backends."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Claims_Extraction import claims_job_handlers, claims_notifications
from tldw_Server_API.app.core.Claims_Extraction.claims_job_contracts import (
    CLAIMS_DELIVER_REVIEW_NOTIFICATION_JOB_TYPE,
    ClaimsJobError,
)
from tldw_Server_API.app.core.Claims_Extraction.claims_notifications import record_review_assignment_notifications
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.errors import MediaConnectionUnavailableError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime import claims_notification_ops
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def assignment_db(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    with scoped_context(user_id=1):
        db = MediaDatabase(str(tmp_path / "claims.db"), client_id="1", backend=backend)
        try:
            media_id, _, _ = db.add_media_with_keywords(
                title="Source",
                media_type="text",
                content="Claim",
                keywords=None,
            )
            db.upsert_claims(
                [
                    {
                        "media_id": media_id,
                        "chunk_index": 0,
                        "claim_text": "Claim",
                        "extractor": "heuristic",
                        "extractor_version": "v1",
                        "chunk_hash": "abc",
                    }
                ]
            )
            row = db.execute_query("SELECT uuid FROM Claims WHERE media_id = ?", (media_id,)).fetchone()
            yield db, str(row["uuid"])
        finally:
            db.close_connection()
            if backend is not None:
                backend.get_pool().close_all()


def test_assignment_notification_batch_order_and_statement_count(assignment_db, monkeypatch):
    db, claim_uuid = assignment_db
    assignments = [
        {"uuid": claim_uuid, "reviewer_id": i if i % 2 else None, "review_group": "group" if i % 2 == 0 else None}
        for i in range(100)
    ]
    assignments.insert(10, {"uuid": "00000000-0000-0000-0000-000000000000"})
    queries = []
    transactions = []
    query = db.execute_query
    txn = db.transaction

    def observe(sql, params=None, **kwargs):
        queries.append((sql, kwargs))
        return query(sql, params, **kwargs)

    @contextmanager
    def transaction():
        with txn() as conn:
            yield conn
        transactions.append("commit")

    monkeypatch.setattr(db, "execute_query", observe)
    monkeypatch.setattr(db, "transaction", transaction)
    ids = record_review_assignment_notifications(db=db, owner_user_id="1", assignments=assignments)
    assert len(set(ids)) == 100
    assert transactions == ["commit"]
    assert len(queries) == 2
    assert queries[0][0].startswith("SELECT") and "FROM Claims " in queries[0][0]
    assert "INSERT INTO claims_notifications" in queries[1][0] and " RETURNING " in queries[1][0]
    assert not any(kwargs.get("commit") for _, kwargs in queries)
    rows = {row["id"]: row for row in db.get_claim_notifications_by_ids(ids)}
    assert [(rows[k]["target_user_id"], rows[k]["target_review_group"]) for k in ids] == [
        (str(i), None) if i % 2 else (None, "group") for i in range(100)
    ]


def test_later_assignment_batch_failure_rolls_back_earlier_rows(assignment_db, monkeypatch):
    db, claim_uuid = assignment_db
    query = db.execute_query
    inserts = 0

    def fail_second_batch(sql, params=None, **kwargs):
        nonlocal inserts
        if sql.startswith("INSERT INTO claims_notifications"):
            inserts += 1
            if inserts == 2:
                raise RuntimeError("late batch failure")
        return query(sql, params, **kwargs)

    monkeypatch.setattr(db, "execute_query", fail_second_batch)
    assignments = [{"uuid": claim_uuid, "reviewer_id": i} for i in range(101)]
    with pytest.raises(RuntimeError, match="late batch failure"):
        record_review_assignment_notifications(db=db, owner_user_id="1", assignments=assignments)
    assert db.list_claim_notifications(user_id="1") == []


def test_destination_lease_fences_overlapping_attempts_and_owner(assignment_db, monkeypatch):
    db, _ = assignment_db
    row = db.insert_claim_notification(user_id="1", kind="review_update", payload_json="{}")
    ids = [row["id"]]
    now = 0
    monkeypatch.setattr(claims_notification_ops, "time", SimpleNamespace(time=lambda: now))

    def update(token, accepted=None, owner="1"):
        return db.update_claims_delivery_receipts(
            source="review",
            user_id=owner,
            ids=ids,
            destination="digest",
            token=token,
            accepted=accepted,
        )

    assert update("foreign", owner="2") == (set(), set())
    assert update("original") == (set(ids), set())
    assert update("overlap") == (set(), set())
    now = 901
    assert update("replacement") == (set(ids), set())
    assert update("original", accepted=True) == (set(), set())
    assert update("replacement", accepted=True) == (set(), set(ids))
    assert update("replay") == (set(), set(ids))


async def test_a_notification_whose_receipt_was_lost_is_retried_after_its_reservation(assignment_db, monkeypatch):
    """The reservation blocks earlier retries, which would only use up the job's attempts."""
    db, _ = assignment_db
    db.upsert_claims_monitoring_settings(
        user_id="1", threshold_ratio=None, baseline_ratio=None, slack_webhook_url=None,
        webhook_url="https://example.com/hook", email_recipients=None, enabled=True,
    )
    row = db.insert_claim_notification(user_id="1", kind="review_update", payload_json="{}")
    job = {
        "id": 1, "job_type": CLAIMS_DELIVER_REVIEW_NOTIFICATION_JOB_TYPE, "owner_user_id": "1",
        "payload": {"version": 1, "owner_user_id": "1", "notification_ids": [row["id"]]},
    }
    now = 1000.0
    sends = []
    monkeypatch.setattr(claims_notification_ops, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(claims_job_handlers, "_db_path", lambda _owner: "unused.db")
    monkeypatch.setattr(claims_notifications, "managed_media_database", lambda **_kwargs: nullcontext(db))
    monkeypatch.setattr(claims_notifications, "_deliver_review_webhook", lambda **kw: sends.append(kw["url"]) or True)
    update = MediaDatabase.update_claims_delivery_receipts

    def lose_receipt(self, *, accepted, **kwargs):
        if accepted is not None:
            raise MediaConnectionUnavailableError("PostgreSQL checkout unavailable")
        return update(self, accepted=accepted, **kwargs)

    with monkeypatch.context() as outage:
        outage.setattr(MediaDatabase, "update_claims_delivery_receipts", lose_receipt)
        with pytest.raises(MediaConnectionUnavailableError):
            await claims_job_handlers.process_claims_job(job)
    now += 10
    with pytest.raises(ClaimsJobError) as reserved:
        await claims_job_handlers.process_claims_job(job)
    assert reserved.value.retryable is True
    assert reserved.value.failure_code == "claims_review_notification_reserved"
    assert len(sends) == 1

    now += reserved.value.backoff_seconds
    assert (await claims_job_handlers.process_claims_job(job))["outcome"] == "ok"
    assert db.get_claim_notification(row["id"])["delivered_at"]


def test_existing_sqlite_notifications_gain_empty_destination_receipts(tmp_path):
    path = str(tmp_path / "existing.db")
    db = MediaDatabase(path, client_id="1")
    try:
        review = db.insert_claim_notification(user_id="1", kind="review_update", payload_json="{}")
        alert = db.insert_claims_monitoring_event(
            user_id="1",
            event_type="unsupported_ratio",
            severity="warning",
            payload_json="{}",
        )
        db.execute_query("ALTER TABLE claims_notifications DROP COLUMN delivery_receipts", commit=True)
        db.execute_query("ALTER TABLE claims_monitoring_events DROP COLUMN delivery_receipts", commit=True)
    finally:
        db.close_connection()
    reopened = MediaDatabase(path, client_id="1")
    try:
        for source, source_id in (("review", review["id"]), ("alert", alert["id"])):
            assert reopened.update_claims_delivery_receipts(
                source=source,
                user_id="1",
                ids=[source_id],
                destination="digest",
                token="worker",
                accepted=None,
            ) == ({source_id}, set())
    finally:
        reopened.close_connection()
