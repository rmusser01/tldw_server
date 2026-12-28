"""Email graph relation writes stay bounded and atomic on both content backends."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest) -> Iterator[MediaDatabase]:
    """Use the real graph API and the standard isolated PostgreSQL database."""
    backend = None
    if request.param == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    database = MediaDatabase(":memory:", client_id="42", backend=backend)
    try:
        with scoped_context(user_id=42):
            yield database
    finally:
        database.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _media(db: MediaDatabase, key: str) -> int:
    """Create a distinct media parent for a synthetic email."""
    media_id, _, _ = db.add_media_with_keywords(
        url=f"email://{key}", title=key, content=key, media_type="email", keywords=[]
    )
    assert media_id is not None
    return int(media_id)


@pytest.mark.parametrize(("count", "batches"), [(1, 1), (100, 1), (201, 3)])
def test_relation_statement_count_scales_by_batch(
    db: MediaDatabase, monkeypatch: pytest.MonkeyPatch, count: int, batches: int
) -> None:
    """Count SQL statements for unique and repeated addresses, labels and files."""
    media_id = _media(db, "counts")
    addresses = [f"p{i}@example.test" for i in range(count)]
    labels = [f"Label{i}" for i in range(count)]
    files = [{"filename": f"file{i}"} for i in range(count)]
    execute = db._execute_with_connection
    binds: list[int] = []

    def observe(conn: Any, query: str, params: Any = None) -> Any:
        if any(
            table in query.lower()
            for table in (
                "email_participants",
                "email_labels",
                "email_message_participants",
                "email_message_labels",
                "email_attachments",
            )
        ):
            binds.append(len(params))
        return execute(conn, query, params)

    with monkeypatch.context() as patch:
        patch.setattr(db, "_execute_with_connection", observe)
        result = db.upsert_email_message_graph(
            media_id=media_id,
            tenant_id="42",
            labels=labels,
            metadata={"email": {"to": ", ".join(addresses * 2), "attachments": files}},
        )

    # Five multi-row inserts. SQLite also looks up the two sets of IDs.
    statements = 5 if db.backend_type == BackendType.POSTGRESQL else 7
    assert len(binds) <= statements * batches
    assert max(binds) <= 700
    detail = db.get_email_message_detail(email_message_id=result["email_message_id"], tenant_id="42")
    assert detail is not None
    assert [row["email"] for row in detail["participants"]["to"]] == sorted(addresses)
    assert [row["label_name"] for row in detail["labels"]] == sorted(labels)
    assert [row["filename"] for row in detail["attachments"]] == [file["filename"] for file in files]


def test_retry_preserves_role_names_label_casing_and_tenant(db: MediaDatabase) -> None:
    """The last nonempty name wins, a missing name keeps the saved one, and the first label case wins."""
    other = db.upsert_email_message_graph(
        media_id=_media(db, "other"),
        tenant_id="43",
        labels=["INBOX"],
        metadata={"email": {"to": "Other <a@example.test>"}},
    )
    media_id = _media(db, "retry")
    first = db.upsert_email_message_graph(
        media_id=media_id,
        tenant_id="42",
        labels=["inbox", "Old"],
        metadata={"email": {"from": "Saved <b@example.test>", "attachments": [{"filename": "old"}]}},
    )
    email = {
        "to": "First <A@example.test>, a@example.test, b@example.test",
        "cc": "Last <a@example.test>, A@example.test",
        "bcc": "B@example.test",
        "labels": ["inbox"],
        "attachments": [{"name": "same", "size": "12", "text_extracted": True}, {"filename": "same", "size": "bad"}],
    }
    for _ in range(2):
        retry = db.upsert_email_message_graph(
            media_id=media_id,
            tenant_id="42",
            labels=[" Inbox ", "INBOX"],
            metadata={"email": email},
        )
        assert retry["email_message_id"] == first["email_message_id"]

    detail = db.get_email_message_detail(email_message_id=first["email_message_id"], tenant_id="42")
    assert detail is not None
    a = {"email": "a@example.test", "display_name": "Last"}
    b = {"email": "b@example.test", "display_name": "Saved"}
    assert detail["participants"] == {"from": [], "to": [a, b], "cc": [a], "bcc": [b]}
    assert detail["labels"] == [{"label_key": "inbox", "label_name": "Inbox"}]
    assert [(f["filename"], f["size_bytes"], f["extracted_text_available"]) for f in detail["attachments"]] == [
        ("same", 12, True),
        ("same", None, False),
    ]
    untouched = db.get_email_message_detail(email_message_id=other["email_message_id"], tenant_id="43")
    assert untouched is not None
    assert untouched["participants"]["to"] == [{"email": "a@example.test", "display_name": "Other"}]
    assert untouched["labels"] == [{"label_key": "inbox", "label_name": "INBOX"}]


def test_late_attachment_failure_rolls_back_entire_replacement(
    db: MediaDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the first attachment batch restores the previous graph, including shared names."""
    media_id = _media(db, "rollback")
    result = db.upsert_email_message_graph(
        media_id=media_id,
        tenant_id="42",
        labels=["Inbox"],
        body_text="before",
        metadata={"email": {"from": "Saved <a@example.test>", "attachments": [{"filename": "original"}]}},
    )
    message_id = result["email_message_id"]
    before = db.get_email_message_detail(email_message_id=message_id, tenant_id="42")
    assert before is not None
    execute = db._execute_with_connection

    def fail_late(conn: Any, query: str, params: Any = None) -> Any:
        if "INSERT INTO email_attachments" in query and "last.txt" in params:
            raise RuntimeError("late attachment failure")
        return execute(conn, query, params)

    files = [{"filename": "first.txt"}] * 100 + [{"filename": "last.txt"}]
    with monkeypatch.context() as patch:
        patch.setattr(db, "_execute_with_connection", fail_late)
        with pytest.raises(RuntimeError, match="late attachment failure"):
            db.upsert_email_message_graph(
                media_id=media_id,
                tenant_id="42",
                labels=["INBOX"],
                body_text="after",
                metadata={"email": {"cc": "Changed <a@example.test>", "attachments": files}},
            )
    assert db.get_email_message_detail(email_message_id=message_id, tenant_id="42") == before
