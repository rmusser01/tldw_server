from __future__ import annotations

import asyncio
import contextlib
import sqlite3

import pytest

from tldw_Server_API.app.core.Claims_Extraction import (
    claims_jobs,
    claims_notifications,
    claims_rebuild_service,
    claims_utils,
    ingestion_claims,
)
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.unit


class _InlineLoop:
    async def run_in_executor(self, _executor, func, *args):
        return func(*args)


@pytest.mark.asyncio
async def test_persist_claims_if_applicable_uses_managed_media_database(monkeypatch):
    events = []

    class _FakeDb:
        pass

    @contextlib.contextmanager
    def _fake_managed_media_database(client_id, **kwargs):
        events.append(("open", client_id, kwargs))
        yield _FakeDb()

    def _fake_store_claims(
        db,
        *,
        media_id,
        chunk_texts_by_index,
        claims,
        extractor,
        extractor_version,
        replace,
    ):
        events.append(
            (
                "store_claims",
                db.__class__.__name__,
                media_id,
                chunk_texts_by_index,
                claims,
                extractor,
                extractor_version,
                replace,
            )
        )
        return 2

    monkeypatch.setattr(
        claims_utils,
        "MediaDatabase",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("claims_utils should not construct MediaDatabase directly")
        ),
        raising=False,
    )
    monkeypatch.setattr(
        claims_utils,
        "managed_media_database",
        _fake_managed_media_database,
        raising=False,
    )
    monkeypatch.setattr(claims_utils, "store_claims", _fake_store_claims)

    process_result = {"claims_details": {"enabled": True}}
    claims_context = {
        "claims": [{"claim_text": "Example claim"}],
        "chunk_text_map": {0: "Example source text"},
        "extractor": "heuristic",
    }

    await claims_utils.persist_claims_if_applicable(
        claims_context=claims_context,
        media_id=42,
        db_path="/tmp/claims-utils.db",
        client_id="claims-worker",
        loop=_InlineLoop(),
        process_result=process_result,
    )

    assert process_result["claims_details"]["stored_in_db"] == 2
    assert events == [
        (
            "open",
            "claims-worker",
            {
                "db_path": "/tmp/claims-utils.db",
                "initialize": False,
                "suppress_close_exceptions": claims_utils._CLAIMS_DB_EXCEPTIONS,
            },
        ),
        (
            "store_claims",
            "_FakeDb",
            42,
            {0: "Example source text"},
            [{"claim_text": "Example claim"}],
            "heuristic",
            "v1",
            True,
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.postgres
async def test_ingestion_saves_claims_under_postgres_row_security(pg_restricted_backend, monkeypatch):
    """The worker thread must act as the ingesting user, or the policy refuses the claims (TASK-17965)."""
    with scoped_context(user_id=42, is_admin=False):
        db = MediaDatabase(db_path=":memory:", client_id="42", backend=pg_restricted_backend)
        media_id, _, _ = db.add_media_with_keywords(
            title="Notes", content="The observatory opens at noon.", media_type="document", keywords=[], owner_user_id=42
        )

        @contextlib.contextmanager
        def same_database(client_id, **_kwargs):
            worker = MediaDatabase(
                db_path=":memory:", client_id=client_id, backend=pg_restricted_backend, existing_only=True
            )
            try:
                yield worker
            finally:
                worker.close_connection()

        monkeypatch.setattr(claims_utils, "managed_media_database", same_database)
        result = {"db_id": media_id, "claims_details": {"enabled": True}}
        await claims_utils.persist_claims_if_applicable(
            claims_context={
                "claims": [{"claim_text": "The observatory opens at noon.", "chunk_index": 0}],
                "chunk_text_map": {0: "The observatory opens at noon."},
                "extractor": "heuristic",
            },
            media_id=media_id,
            db_path=":memory:",
            client_id="42",
            loop=asyncio.get_running_loop(),
            process_result=result,
        )
        assert result["claims_details"]["stored_in_db"] == 1
        saved = db.execute_query("SELECT claim_text FROM Claims WHERE media_id = ?", (media_id,)).fetchall()
        assert [row["claim_text"] for row in saved] == ["The observatory opens at noon."]
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [DatabaseError, BackendDatabaseError, RuntimeError])
async def test_a_failed_claims_save_warns_but_keeps_the_saved_media(monkeypatch, error):
    def refuse(*_args, **_kwargs):
        raise error("INSERT INTO Claims refused")

    monkeypatch.setattr(claims_utils, "managed_media_database", refuse)
    result = {"db_id": 42, "claims_details": {"enabled": True}}
    await claims_utils.persist_claims_if_applicable(
        claims_context={"claims": [{"claim_text": "Example"}]},
        media_id=42,
        db_path="/tmp/claims-utils.db",
        client_id="1",
        loop=_InlineLoop(),
        process_result=result,
    )
    assert result["db_id"] == 42
    assert result["claims_details"]["stored_in_db"] == 0
    assert result["claims_details"]["storage_error"] == "Claims could not be saved."
    assert result["warnings"] == ["Claims could not be saved."]


@pytest.mark.parametrize("failing_step", ["owner lookup", "delivery"])
def test_saved_claims_are_never_reported_as_lost(monkeypatch, failing_step):
    saved = []

    class _Database:
        client_id = "1"
        db_path_str = ":memory:"

        def upsert_claims(self, rows):
            saved.extend(rows)
            return len(rows)

        def execute_query(self, *_args):
            if failing_step == "owner lookup":
                raise DatabaseError("connection lost")
            return self

        def fetchone(self):
            return {"owner_user_id": 1, "client_id": "1"}

    def fail_delivery(**_kwargs):
        raise sqlite3.OperationalError("delivery failed")

    monkeypatch.setattr(
        ingestion_claims,
        "apply_review_rules",
        lambda *, db, claims: [{**row, "reviewer_id": 7} for row in claims],
    )
    monkeypatch.setattr(claims_notifications, "record_review_assignment_notifications", lambda **_kwargs: [1])
    monkeypatch.setattr(claims_notifications, "dispatch_claim_review_notifications", fail_delivery)
    monkeypatch.setattr(claims_jobs, "claims_jobs_enabled", lambda: False)

    def store():
        return ingestion_claims.store_claims(
            _Database(),
            media_id=1,
            chunk_texts_by_index={0: "Example source text"},
            claims=[{"claim_text": "Example claim", "chunk_index": 0}],
        )

    if failing_step == "owner lookup":
        with pytest.raises(DatabaseError):
            store()
        assert saved == []
    else:
        assert store() == len(saved) == 1


class _Reprocessing:
    """One media item with a saved claim, reprocessed through the real function on a real database."""

    def __init__(self, db):
        self.db = db
        self.media_id, _, _ = db.add_media_with_keywords(
            title="Notes", content="The observatory opens at noon.", media_type="document", keywords=[], owner_user_id=1
        )

    async def save(self, *texts):
        result = {"db_id": self.media_id, "status": "Success"}
        await claims_utils.persist_claims_if_applicable(
            claims_context={
                "claims": [{"claim_text": text, "chunk_index": 0} for text in texts],
                "chunk_text_map": {0: "The observatory opens at noon."},
            },
            media_id=self.media_id,
            db_path=self.db.db_path_str,
            client_id="1",
            loop=asyncio.get_running_loop(),
            process_result=result,
        )
        return result

    def active(self):
        rows = self.db.execute_query(
            "SELECT claim_text FROM Claims WHERE media_id = ? AND deleted = ? ORDER BY id", (self.media_id, False)
        ).fetchall()
        return [row["claim_text"] for row in rows]


@pytest.fixture(
    params=["sqlite", pytest.param("postgres", marks=[pytest.mark.integration, pytest.mark.postgres])]
)
def reprocessing(request, tmp_path, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    path = str(tmp_path / "claims.db")

    @contextlib.contextmanager
    def same_database(client_id, **_kwargs):
        worker = MediaDatabase(db_path=path, client_id=client_id, backend=backend, existing_only=True)
        try:
            yield worker
        finally:
            worker.close_connection()

    if backend is not None:
        monkeypatch.setattr(claims_utils, "managed_media_database", same_database)
    monkeypatch.setattr(claims_jobs, "claims_jobs_enabled", lambda: False)
    with scoped_context(user_id=1, is_admin=False):
        db = MediaDatabase(db_path=path, client_id="1", backend=backend)
        try:
            yield _Reprocessing(db)
        finally:
            db.close_connection()


def _raise(error):
    def fail(*_args, **_kwargs):
        raise error("database unavailable")

    return fail


def _assert_save_reported_as_failed(result):
    assert result["status"] == "Success"
    assert result["claims_details"]["stored_in_db"] == 0
    assert result["claims_details"]["storage_error"] == "Claims could not be saved."
    assert result["warnings"] == ["Claims could not be saved."]


@pytest.mark.asyncio
async def test_reprocessing_replaces_the_claims(reprocessing):
    await reprocessing.save("Old one", "Old two")
    result = await reprocessing.save("New")
    assert reprocessing.active() == ["New"]
    assert result["claims_details"]["stored_in_db"] == 1
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_reprocessing_that_finds_no_claims_clears_the_old_ones(reprocessing):
    await reprocessing.save("Old")
    result = await reprocessing.save()
    assert reprocessing.active() == []
    assert result["claims_details"] == {"stored_in_db": 0}
    assert "warnings" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_save",
    [_raise(sqlite3.OperationalError), _raise(DatabaseError), _raise(BackendDatabaseError), lambda *_args: 0],
    ids=["driver error", "media database error", "backend error", "nothing stored"],
)
async def test_a_failed_save_keeps_the_old_claims(reprocessing, monkeypatch, failing_save):
    await reprocessing.save("Old")
    with monkeypatch.context() as outage:
        outage.setattr(MediaDatabase, "upsert_claims", failing_save)
        result = await reprocessing.save("New")
    _assert_save_reported_as_failed(result)
    assert reprocessing.active() == ["Old"]
    await reprocessing.save("New")
    assert reprocessing.active() == ["New"]


@pytest.mark.asyncio
@pytest.mark.parametrize("texts", [["New"], []], ids=["replacement", "no claims"])
@pytest.mark.parametrize("error", [OSError, DatabaseError])
async def test_a_failed_delete_stops_the_save(reprocessing, monkeypatch, error, texts):
    await reprocessing.save("Old")
    monkeypatch.setattr(MediaDatabase, "soft_delete_claims_for_media", _raise(error))
    result = await reprocessing.save(*texts)
    _assert_save_reported_as_failed(result)
    assert reprocessing.active() == ["Old"]


@pytest.mark.asyncio
async def test_a_failed_commit_keeps_the_old_claims(reprocessing, monkeypatch):
    await reprocessing.save("Old")
    transaction, upsert_claims = MediaDatabase.transaction, MediaDatabase.upsert_claims
    inserted = []

    def insert(self, claims):
        inserted.append(True)
        return upsert_claims(self, claims)

    @contextlib.contextmanager
    def fail_at_commit(self, **kwargs):
        outermost = self._get_txn_conn() is None
        with transaction(self, **kwargs) as conn:
            yield conn
            if outermost and inserted:
                raise sqlite3.OperationalError("commit failed")

    with monkeypatch.context() as outage:
        outage.setattr(MediaDatabase, "upsert_claims", insert)
        outage.setattr(MediaDatabase, "transaction", fail_at_commit)
        result = await reprocessing.save("New")
    _assert_save_reported_as_failed(result)
    assert reprocessing.active() == ["Old"]


@pytest.mark.asyncio
async def test_reviewers_are_notified_only_after_the_replacement_is_committed(reprocessing, monkeypatch):
    db = reprocessing.db
    await reprocessing.save("Old")
    db.create_claim_review_rule(
        user_id="1", priority=1, predicate_json="{}", reviewer_id=42, review_group=None, active=True
    )
    delivered = []

    def deliver(*, notification_ids, **_kwargs):
        # Real delivery reads through its own connection, so it sees only committed rows.
        delivered.append((len(db.get_claim_notifications_by_ids(notification_ids)), reprocessing.active()))

    monkeypatch.setattr(claims_notifications, "dispatch_claim_review_notifications", deliver)
    await reprocessing.save("New")
    assert delivered == [(1, ["New"])]


@pytest.mark.asyncio
async def test_a_failed_notification_write_keeps_the_new_claims(reprocessing, monkeypatch):
    await reprocessing.save("Old")
    reprocessing.db.create_claim_review_rule(
        user_id="1", priority=1, predicate_json="{}", reviewer_id=42, review_group=None, active=True
    )

    def refused_by_the_database(self, **_kwargs):
        # A real SQL error: PostgreSQL would abort any transaction still open around it.
        self.execute_query("INSERT INTO claims_notifications (no_such_column) VALUES (1)")

    monkeypatch.setattr(MediaDatabase, "insert_claim_assignment_notifications", refused_by_the_database)
    result = await reprocessing.save("New")
    assert result["claims_details"]["stored_in_db"] == 1
    assert reprocessing.active() == ["New"]


def _replace(reprocessing, text):
    return ingestion_claims.store_claims(
        reprocessing.db,
        media_id=reprocessing.media_id,
        chunk_texts_by_index={},
        claims=[{"claim_text": text, "chunk_index": 0}],
        replace=True,
    )


@pytest.mark.asyncio
async def test_a_failed_replacement_also_rolls_back_a_callers_transaction(reprocessing, monkeypatch):
    await reprocessing.save("Old")
    monkeypatch.setattr(MediaDatabase, "upsert_claims", _raise(sqlite3.OperationalError))
    with pytest.raises(sqlite3.OperationalError), reprocessing.db.transaction():
        _replace(reprocessing, "New")
    assert reprocessing.active() == ["Old"]


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.parametrize("reprocessing", ["postgres"], indirect=True)
async def test_overlapping_replacements_leave_only_the_last_claims(reprocessing):
    """SQLite allows one writer at a time; PostgreSQL has to make the second replacement wait."""
    await reprocessing.save("Old")
    waiting_for_us = "SELECT 1 FROM pg_locks WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))"
    with reprocessing.db.transaction():
        _replace(reprocessing, "First")
        second = asyncio.create_task(reprocessing.save("Second"))
        for _ in range(600):
            await asyncio.sleep(0.05)
            if second.done() or reprocessing.db.execute_query(waiting_for_us).fetchone():
                break
        else:
            pytest.fail("the second replacement never waited for the first")
        assert not second.done()
    assert (await second)["claims_details"]["stored_in_db"] == 1
    assert reprocessing.active() == ["Second"]


@pytest.fixture
def rebuild(reprocessing, monkeypatch):
    """Run a background rebuild of the media item that finds the given claims."""
    monkeypatch.setattr(claims_rebuild_service, "managed_media_database", claims_utils.managed_media_database)

    def run(*texts):
        claims = [{"claim_text": text, "chunk_index": 0} for text in texts]
        monkeypatch.setattr(claims_rebuild_service, "extract_claims_for_chunks", lambda *_args, **_kwargs: claims)
        return claims_rebuild_service.rebuild_claims_for_media(
            db_path=reprocessing.db.db_path_str, media_id=reprocessing.media_id
        )

    return run


@pytest.mark.asyncio
async def test_a_rebuild_replaces_the_claims_and_counts_both_sets(reprocessing, rebuild):
    await reprocessing.save("Old one", "Old two")
    assert rebuild("New") == {"outcome": "ok", "media_id": reprocessing.media_id, "deleted": 2, "inserted": 1}
    assert reprocessing.active() == ["New"]


@pytest.mark.asyncio
async def test_a_rebuild_that_finds_no_claims_clears_the_old_ones(reprocessing, rebuild):
    await reprocessing.save("Old one", "Old two")
    result = rebuild()
    assert (result["outcome"], result["deleted"], result["inserted"]) == ("ok", 2, 0)
    assert reprocessing.active() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing_save", "error"),
    [
        (_raise(sqlite3.OperationalError), sqlite3.OperationalError),
        (_raise(DatabaseError), DatabaseError),
        (_raise(BackendDatabaseError), BackendDatabaseError),
        (lambda *_args: 0, RuntimeError),
    ],
    ids=["driver error", "media database error", "backend error", "nothing stored"],
)
async def test_a_failed_rebuild_raises_and_keeps_the_old_claims(
    reprocessing, rebuild, monkeypatch, failing_save, error
):
    await reprocessing.save("Old")
    monkeypatch.setattr(MediaDatabase, "upsert_claims", failing_save)
    with pytest.raises(error):
        rebuild("New")
    assert reprocessing.active() == ["Old"]


@pytest.mark.asyncio
async def test_a_rebuild_notifies_reviewers_only_after_the_commit(reprocessing, rebuild, monkeypatch):
    db = reprocessing.db
    await reprocessing.save("Old")
    db.create_claim_review_rule(
        user_id="1", priority=1, predicate_json="{}", reviewer_id=42, review_group=None, active=True
    )
    delivered = []

    def deliver(*, notification_ids, **_kwargs):
        # Real delivery reads through its own connection, so it sees only committed rows.
        delivered.append((len(db.get_claim_notifications_by_ids(notification_ids)), reprocessing.active()))

    monkeypatch.setattr(claims_notifications, "dispatch_claim_review_notifications", deliver)
    rebuild("New")
    assert delivered == [(1, ["New"])]


@pytest.mark.asyncio
async def test_a_rebuild_keeps_its_claims_when_the_notification_write_fails(reprocessing, rebuild, monkeypatch):
    await reprocessing.save("Old")
    reprocessing.db.create_claim_review_rule(
        user_id="1", priority=1, predicate_json="{}", reviewer_id=42, review_group=None, active=True
    )

    def refused_by_the_database(self, **_kwargs):
        # A real SQL error: PostgreSQL would abort any transaction still open around it.
        self.execute_query("INSERT INTO claims_notifications (no_such_column) VALUES (1)")

    monkeypatch.setattr(MediaDatabase, "insert_claim_assignment_notifications", refused_by_the_database)
    assert rebuild("New")["inserted"] == 1
    assert reprocessing.active() == ["New"]
