from __future__ import annotations

import asyncio
import contextlib
import sqlite3

import pytest

from tldw_Server_API.app.core.Claims_Extraction import (
    claims_jobs,
    claims_notifications,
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
        def soft_delete_claims_for_media(self, media_id: int) -> None:
            events.append(("soft_delete", media_id))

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
        ("soft_delete", 42),
        (
            "store_claims",
            "_FakeDb",
            42,
            {0: "Example source text"},
            [{"claim_text": "Example claim"}],
            "heuristic",
            "v1",
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.postgres
async def test_ingestion_saves_claims_under_postgres_row_security(pg_restricted_backend, monkeypatch):
    """The worker thread must act as the ingesting user, or the policy refuses the claims (TASK-16935)."""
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
