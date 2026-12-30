import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    get_auth_principal,
    get_login_db_connection,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import email as email_endpoint
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.config import API_V1_PREFIX
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.DB_Backups import restore_sqlite_database_file
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.schema.backends import (
    sqlite_helpers as sqlite_schema_helpers,
)
from tldw_Server_API.app.core.DB_Management.media_db.schema.email_schema_structures import (
    sqlite_email_fts_current,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


class _FakeEmailDB:
    last_search_kwargs: dict | None = None
    last_detail_kwargs: dict | None = None
    last_sync_state_kwargs: list[dict] | None = None
    sync_state_by_source_key: dict[str, dict] = {}

    def search_email_messages(self, *, query=None, limit=50, offset=0, **_kwargs):
        type(self).last_search_kwargs = dict(_kwargs)
        if query and "(" in str(query):
            raise InputError("Parentheses are not supported in email query v1.")
        if query == "multi":
            rows = [
                {
                    "email_message_id": 1,
                    "media_id": 10,
                    "media_title": "Budget Q1",
                    "subject": "Budget Q1",
                },
                {
                    "email_message_id": 2,
                    "media_id": 11,
                    "media_title": "Budget Q2",
                    "subject": "Budget Q2",
                },
            ]
            return rows[offset : offset + limit], 2
        rows = [
            {
                "email_message_id": 1,
                "media_id": 10,
                "media_title": "Budget Q1",
                "subject": "Budget Q1",
            }
        ]
        return rows[offset : offset + limit], 1

    def get_email_message_detail(self, *, email_message_id: int, **_kwargs):
        type(self).last_detail_kwargs = dict(_kwargs)
        if int(email_message_id) == 1:
            return {
                "email_message_id": 1,
                "message_id": "<msg-1@example.com>",
                "source_message_id": "source-msg-1",
                "subject": "Budget Q1",
                "internal_date": "2025-01-10T09:00:00+00:00",
                "body_text": "Budget planning details",
                "has_attachments": True,
                "media": {"id": 10, "uuid": "abc", "url": "email://1", "title": "Budget Q1"},
                "source": {
                    "id": 2,
                    "provider": "upload",
                    "source_key": "upload:inbox",
                    "display_name": "Inbox Upload",
                },
                "participants": {
                    "from": [{"email": "alice@example.com", "display_name": "Alice"}],
                    "to": [{"email": "bob@example.com", "display_name": "Bob"}],
                    "cc": [],
                    "bcc": [],
                },
                "labels": [{"label_key": "Inbox", "label_name": "Inbox"}],
                "attachments": [
                    {
                        "id": 5,
                        "filename": "budget.xlsx",
                        "content_type": "application/vnd.ms-excel",
                        "size_bytes": 128,
                        "content_id": "<cid-5>",
                        "disposition": "attachment",
                        "extracted_text_available": False,
                    }
                ],
                "raw_metadata": {"email": {"subject": "Budget Q1"}},
                "search_text": {
                    "from": "alice@example.com",
                    "to": "bob@example.com",
                    "cc": "",
                    "bcc": "",
                    "labels": "Inbox",
                },
            }
        return None

    def get_email_sync_state(self, *, provider: str, source_key: str, tenant_id=None):
        if type(self).last_sync_state_kwargs is None:
            type(self).last_sync_state_kwargs = []
        type(self).last_sync_state_kwargs.append(
            {
                "provider": provider,
                "source_key": str(source_key),
                "tenant_id": str(tenant_id) if tenant_id is not None else None,
            }
        )
        return type(self).sync_state_by_source_key.get(str(source_key))


@pytest.fixture()
def email_search_client(monkeypatch):
    monkeypatch.setenv("TEST_MODE", "true")
    _FakeEmailDB.last_search_kwargs = None
    _FakeEmailDB.last_detail_kwargs = None
    _FakeEmailDB.last_sync_state_kwargs = None
    _FakeEmailDB.sync_state_by_source_key = {}
    app = FastAPI()
    app.include_router(email_endpoint.router, prefix=f"{API_V1_PREFIX}/email")
    app.dependency_overrides[get_media_db_for_user] = lambda: _FakeEmailDB()
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user",
        user_id=7,
        roles=["admin"],
        permissions=[],
        is_admin=True,
    )

    async def _fake_db():
        yield object()

    app.dependency_overrides[get_login_db_connection] = _fake_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_email_search_endpoint_returns_paginated_payload(email_search_client):
    response = email_search_client.get("/api/v1/email/search", params={"q": "budget"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert "items" in body and isinstance(body["items"], list)
    assert "pagination" in body and isinstance(body["pagination"], dict)
    assert body["pagination"]["total"] == 1


@pytest.fixture
def native_mailbox(tmp_path, monkeypatch, request):
    monkeypatch.setenv("TEST_MODE", "true")
    backend = None
    if getattr(request, "param", "sqlite") == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
    db = MediaDatabase(str(tmp_path / "mail.db"), client_id="42", backend=backend)
    app = FastAPI()
    app.include_router(email_endpoint.router, prefix=f"{API_V1_PREFIX}/email")
    app.dependency_overrides[get_media_db_for_user] = lambda: db
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=42, roles=["user"], permissions=[], is_admin=False,
    )
    try:
        with TestClient(app) as client:
            yield db, client
    finally:
        db.close_connection()
        if backend is None:
            # A later parameter may reuse this path after pytest removes the file.
            reset_managed_sqlite_backends(sqlite_targets=[db.db_path_str])


def _mail_graph(db, source_id, word, labels, *, media_id=None):
    if media_id is None:
        media_id, _, _ = db.add_media_with_keywords(
            url=f"email://fixture/{source_id}", title="Message", media_type="email",
            content="Mail fixture", keywords=[],
        )
    result = db.upsert_email_message_graph(
        media_id=media_id, provider="gmail", source_key="inbox", source_message_id=source_id,
        body_text=f"{word}body", labels=labels,
        metadata={"email": {
            "message_id": f"<{source_id}@example.test>", "date": "2025-01-01T09:00:00Z",
            "subject": f"{word}subject", "from": f"{word}from@example.test",
            "to": f"{word}to@example.test", "cc": f"{word}cc@example.test",
            "bcc": f"{word}bcc@example.test",
        }},
    )
    return media_id, result["email_message_id"]


def _search_page(client, term, *, offset=0):
    response = client.get(
        "/api/v1/email/search", params={"q": term, "limit": 1, "offset": offset},
    )
    assert response.status_code == 200, response.text  # nosec B101
    body = response.json()
    return body["pagination"]["total"], [row["email_message_id"] for row in body["items"]]


@pytest.mark.parametrize(
    "native_mailbox",
    ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)],
    indirect=True,
)
@pytest.mark.parametrize("action", ["trash", "soft_delete"])
def test_email_search_and_detail_follow_media_visibility(native_mailbox, action: str) -> None:
    """Both public reads require visible media, even for an already known message ID."""
    db, client = native_mailbox
    with scoped_context(user_id=42):
        media_id, message_id = _mail_graph(db, "one", "cedar", ["evergreen"])
        path = f"/api/v1/email/messages/{message_id}"
        assert _search_page(client, "cedarsubject") == (1, [message_id])
        original = client.get(path)
        assert original.status_code == 200, original.text
        assert original.json()["body_text"] == "cedarbody"

        if action == "trash":
            assert db.mark_as_trash(media_id)
        else:
            assert db.soft_delete_media(media_id)

        assert _search_page(client, "cedarsubject") == (0, [])
        assert client.get(path).status_code == 404
        # PostgreSQL permits the admin scope to read soft-deleted Media.
        with scoped_context(user_id=42, is_admin=True):
            detail = db.get_email_message_detail(email_message_id=message_id, include_deleted=True)
            assert detail is not None and detail["body_text"] == "cedarbody"
            rows, total = db.search_email_messages(query="cedarsubject", include_deleted=True)
            assert total == 1 and rows[0]["email_message_id"] == message_id
            other = db.get_email_message_detail(email_message_id=message_id, tenant_id="user:43", include_deleted=True)
            assert other is None

        if action == "trash":
            assert db.restore_from_trash(media_id)
            assert _search_page(client, "cedarsubject") == (1, [message_id])
            assert client.get(path).json() == original.json()


@pytest.mark.parametrize(
    "native_mailbox",
    ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)],
    indirect=True,
)
def test_email_label_cursor_observes_trash_and_restore_between_pages(native_mailbox):
    """A page token fixes ordering, while visibility follows the current Media row."""
    db, client = native_mailbox
    with scoped_context(user_id=42):
        media_id, older = _mail_graph(db, "older", "cedar", ["green", "evergreen"])
        _, newer = _mail_graph(db, "newer", "pine", ["evergreen"])
        params = {"q": "label:green", "limit": 1, "cursor": ""}
        first = client.get("/api/v1/email/search", params=params)
        assert first.status_code == 200, first.text
        page = first.json()
        assert page["pagination"]["total"] == 2
        assert [row["email_message_id"] for row in page["items"]] == [newer]
        assert page["next_cursor"]
        params["cursor"] = page["next_cursor"]

        assert db.mark_as_trash(media_id)
        hidden = client.get("/api/v1/email/search", params=params)
        assert hidden.status_code == 200, hidden.text
        assert hidden.json()["pagination"]["total"] == 1
        assert hidden.json()["items"] == []
        assert hidden.json()["next_cursor"] is None
        assert client.get(f"/api/v1/email/messages/{older}").status_code == 404

        assert db.restore_from_trash(media_id)
        restored = client.get("/api/v1/email/search", params=params)
        assert restored.status_code == 200, restored.text
        assert restored.json()["pagination"]["total"] == 2
        assert [row["email_message_id"] for row in restored.json()["items"]] == [older]
        assert client.get(f"/api/v1/email/messages/{older}").status_code == 200


def _postings(conn, term):
    return [row[0] for row in conn.execute(
        "SELECT rowid FROM email_fts WHERE email_fts MATCH ? ORDER BY rowid", (term,),
    )]


def test_native_graph_replay_replaces_all_searchable_text_and_keeps_pagination(native_mailbox):
    db, client = native_mailbox
    media_id, first = _mail_graph(db, "one", "alder", ["evergreen", "copper"])
    _, second = _mail_graph(db, "two", "elm", ["evergreen"])
    fields = ("subject", "body", "from", "to", "cc", "bcc")
    for field in fields:
        assert _search_page(client, f"alder{field}") == (1, [first])  # nosec B101
    for _ in range(2):
        assert _mail_graph(db, "one", "hazel", ["evergreen", "indigo"], media_id=media_id) == (  # nosec B101
            media_id, first,
        )
    for term in ["copper", *(f"alder{field}" for field in fields)]:
        assert _search_page(client, term) == (0, []), term  # nosec B101
    for term in ["indigo", *(f"hazel{field}" for field in fields)]:
        assert _search_page(client, term) == (1, [first]), term  # nosec B101
    assert _search_page(client, "evergreen") == (2, [second])  # nosec B101
    assert _search_page(client, "evergreen", offset=1) == (2, [first])  # nosec B101
    db.get_connection().execute("INSERT INTO email_fts(email_fts, rank) VALUES ('integrity-check', 1)")


def test_native_label_delta_and_hard_delete_remove_postings(native_mailbox):
    db, client = native_mailbox
    _, first = _mail_graph(db, "one", "alder", ["copper", "evergreen"])
    for _ in range(2):
        db.apply_email_label_delta(
            provider="gmail", source_key="inbox", source_message_id="one",
            labels_removed=["copper"], labels_added=["indigo"],
        )
    assert _search_page(client, "label:copper") == (0, [])  # nosec B101
    assert _search_page(client, "copper") == (0, [])  # nosec B101
    assert _search_page(client, "indigo") == (1, [first])  # nosec B101
    assert _search_page(client, "evergreen") == (1, [first])  # nosec B101
    db.apply_email_label_delta(
        provider="gmail", source_key="inbox", source_message_id="one",
        labels_removed=["indigo", "evergreen"],
    )
    assert _postings(db.get_connection(), "indigo OR evergreen") == []  # nosec B101
    assert _search_page(client, "aldersubject") == (1, [first])  # nosec B101
    assert db.hard_delete_email_tenant_data()["deleted_media_count"] == 1  # nosec B101
    assert _search_page(client, "aldersubject") == (0, [])  # nosec B101
    assert _postings(db.get_connection(), "aldersubject OR indigo OR evergreen") == []  # nosec B101
    db.get_connection().execute("INSERT INTO email_fts(email_fts, rank) VALUES ('integrity-check', 1)")


def test_native_email_postings_follow_transaction_rollback(native_mailbox):
    db, client = native_mailbox
    _, message_id = _mail_graph(db, "one", "alder", [])
    with pytest.raises(RuntimeError, match="cancel edit"), db.transaction() as conn:
        conn.execute("UPDATE email_messages SET subject = ? WHERE id = ?", ("maple", message_id))
        assert _postings(conn, "aldersubject") == []  # nosec B101
        assert _postings(conn, "maple") == [message_id]  # nosec B101
        raise RuntimeError("cancel edit")
    assert _search_page(client, "aldersubject") == (1, [message_id])  # nosec B101
    assert _search_page(client, "maple") == (0, [])  # nosec B101


def _legacy_subject_edit(db, message_id):
    conn = db.get_connection()
    # Recreate the legacy external-content schema, which had no maintenance triggers.
    for (drop_trigger,) in conn.execute(
        "SELECT 'DROP TRIGGER ' || quote(name) FROM sqlite_master WHERE type='trigger' "
        "AND tbl_name='email_messages' AND instr(lower(sql), 'email_fts') > 0"
    ).fetchall():
        conn.execute(drop_trigger)
    conn.execute("UPDATE email_messages SET subject = 'revised' WHERE id = ?", (message_id,))
    # The old writer indexed the new values without removing the old values.
    conn.execute(
        "INSERT OR REPLACE INTO email_fts(rowid, subject, body_text, from_text, to_text, cc_text, bcc_text, label_text) "
        "SELECT id, subject, body_text, from_text, to_text, cc_text, bcc_text, label_text "
        "FROM email_messages WHERE id = ?", (message_id,),
    )
    conn.commit()


def test_legacy_email_postings_rebuild_once_after_interrupted_upgrade(native_mailbox, monkeypatch):
    db, client = native_mailbox
    _, message_id = _mail_graph(db, "one", "alder", [])
    _legacy_subject_edit(db, message_id)
    assert _search_page(client, "aldersubject") == (1, [message_id])  # nosec B101

    def reject_rebuild(action, table, *_):
        if action == sqlite3.SQLITE_INSERT and table == "email_fts":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.close_connection()
    statements = []
    ensure = MediaDatabase._ensure_sqlite_email_schema
    reject = True

    def trace_upgrade(instance, connection):
        connection.set_trace_callback(statements.append)
        connection.set_authorizer(reject_rebuild if reject else None)
        try:
            ensure(instance, connection)
        finally:
            connection.set_authorizer(None)
            connection.set_trace_callback(None)

    monkeypatch.setattr(MediaDatabase, "_ensure_sqlite_email_schema", trace_upgrade)
    with pytest.raises(DatabaseError, match="email search index"):
        MediaDatabase(db.db_path_str, client_id="42")
    conn = db.get_connection()
    assert _postings(conn, "aldersubject") == [message_id]  # nosec B101
    assert _postings(conn, "revised") == [message_id]  # nosec B101
    reject = False
    for _ in range(2):
        reopened = MediaDatabase(db.db_path_str, client_id="42")
        try:
            assert _postings(reopened.get_connection(), "aldersubject") == []  # nosec B101
            assert _postings(reopened.get_connection(), "revised") == [message_id]  # nosec B101
        finally:
            reopened.close_connection()
    assert sum("insert into email_fts(email_fts) values ('rebuild')" in s.lower() for s in statements) == 1  # nosec B101
    assert _search_page(client, "aldersubject") == (0, [])  # nosec B101
    assert _search_page(client, "revised") == (1, [message_id])  # nosec B101


def test_legacy_email_postings_retry_after_transient_index_ddl_lock(native_mailbox, monkeypatch):
    db, client = native_mailbox
    _, message_id = _mail_graph(db, "one", "alder", [])
    _legacy_subject_edit(db, message_id)
    db.close_connection()
    sqlite_schema_helpers.reset_schema_verification_cache()

    ensure = MediaDatabase._ensure_sqlite_email_schema
    statements: list[str] = []
    ensure_calls = 0
    fail_index_ddl = True

    class _LockedIndexConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def executescript(self, sql: str):
            return self._inner.executescript(sql)

        def execute(self, sql: str, *args, **kwargs):
            if fail_index_ddl and "idx_email_message_count_cover" in sql:
                raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)

    def intercept_email_schema(instance, connection):
        nonlocal ensure_calls
        ensure_calls += 1
        if fail_index_ddl:
            ensure(instance, _LockedIndexConn(connection))
            return
        connection.set_trace_callback(statements.append)
        try:
            ensure(instance, connection)
        finally:
            connection.set_trace_callback(None)

    monkeypatch.setattr(MediaDatabase, "_ensure_sqlite_email_schema", intercept_email_schema)
    with pytest.raises(DatabaseError, match="email search index"):
        MediaDatabase(db.db_path_str, client_id="42")
    assert db.db_path_str not in sqlite_schema_helpers._VERIFIED_SCHEMAS  # nosec B101
    assert not sqlite_email_fts_current(db.get_connection())  # nosec B101
    db.close_connection()

    fail_index_ddl = False
    for _ in range(2):
        reopened = MediaDatabase(db.db_path_str, client_id="42")
        try:
            assert _postings(reopened.get_connection(), "aldersubject") == []  # nosec B101
            assert _postings(reopened.get_connection(), "revised") == [message_id]  # nosec B101
        finally:
            reopened.close_connection()
    assert db.db_path_str in sqlite_schema_helpers._VERIFIED_SCHEMAS  # nosec B101
    assert ensure_calls == 2  # nosec B101
    assert sum("insert into email_fts(email_fts) values ('rebuild')" in s.lower() for s in statements) == 1  # nosec B101
    assert _search_page(client, "aldersubject") == (0, [])  # nosec B101
    assert _search_page(client, "revised") == (1, [message_id])  # nosec B101


def test_warm_database_rebuilds_email_index_after_in_place_legacy_restore(native_mailbox, tmp_path):
    db, client = native_mailbox
    backup_path = tmp_path / "old-mail.db"
    old = MediaDatabase(str(backup_path), client_id="42")
    try:
        _, message_id = _mail_graph(old, "one", "alder", [])
        _legacy_subject_edit(old, message_id)
    finally:
        old.close_connection()
    for _ in range(3):
        warm = MediaDatabase(db.db_path_str, client_id="42")
        warm.close_connection()
    restore_sqlite_database_file(source_db_path=str(backup_path), target_db_path=db.db_path_str)

    reopened = MediaDatabase(db.db_path_str, client_id="42")
    try:
        assert _search_page(client, "aldersubject") == (0, [])  # nosec B101
        assert _search_page(client, "revised") == (1, [message_id])  # nosec B101
    finally:
        reopened.close_connection()


def test_email_search_endpoint_includes_canonical_offset_pagination(email_search_client) -> None:
    response = email_search_client.get("/api/v1/email/search", params={"q": "multi", "limit": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pagination"]["mode"] == "offset"
    assert body["pagination"]["has_more"] is True
    assert body["pagination"]["next_offset"] == 1
    assert body["has_more"] is True
    assert body["next_offset"] == 1


def test_email_search_endpoint_returns_400_on_parse_error(email_search_client):
    response = email_search_client.get("/api/v1/email/search", params={"q": "(budget)"})
    assert response.status_code == 400


def test_email_detail_endpoint_returns_message_graph(email_search_client):
    response = email_search_client.get("/api/v1/email/messages/1")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["email_message_id"] == 1
    assert body["participants"]["from"][0]["email"] == "alice@example.com"
    assert body["labels"][0]["label_name"] == "Inbox"
    assert body["attachments"][0]["filename"] == "budget.xlsx"


def test_email_detail_endpoint_returns_404_when_missing(email_search_client):
    response = email_search_client.get("/api/v1/email/messages/999")
    assert response.status_code == 404


def test_email_search_endpoint_returns_404_when_operator_search_flag_disabled(
    email_search_client,
    monkeypatch,
):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_OPERATOR_SEARCH_ENABLED", False)
    response = email_search_client.get("/api/v1/email/search", params={"q": "budget"})
    assert response.status_code == 404


def test_email_detail_endpoint_returns_404_when_operator_search_flag_disabled(
    email_search_client,
    monkeypatch,
):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_OPERATOR_SEARCH_ENABLED", False)
    response = email_search_client.get("/api/v1/email/messages/1")
    assert response.status_code == 404


def test_email_search_endpoint_passes_include_deleted_false(email_search_client):
    response = email_search_client.get("/api/v1/email/search", params={"q": "budget"})
    assert response.status_code == 200
    assert _FakeEmailDB.last_search_kwargs == {"include_deleted": False}


def test_email_detail_endpoint_passes_include_deleted_false(email_search_client):
    response = email_search_client.get("/api/v1/email/messages/1")
    assert response.status_code == 200
    assert _FakeEmailDB.last_detail_kwargs == {"include_deleted": False}


def test_email_sources_endpoint_returns_sync_status_states(email_search_client, monkeypatch):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)

    async def _fake_list_connector_sources(_db, user_id):
        assert user_id == 7
        return [
            {
                "id": 11,
                "account_id": 1,
                "provider": "gmail",
                "remote_id": "INBOX",
                "type": "label",
                "path": "INBOX",
                "options": {"query": "is:unread"},
                "enabled": True,
                "last_synced_at": "2026-02-10T10:00:00+00:00",
            },
            {
                "id": 22,
                "account_id": 1,
                "provider": "gmail",
                "remote_id": "Label_123",
                "type": "label",
                "path": "Projects",
                "options": {},
                "enabled": True,
                "last_synced_at": None,
            },
            {
                "id": 33,
                "account_id": 1,
                "provider": "gmail",
                "remote_id": "Label_456",
                "type": "label",
                "path": "Alerts",
                "options": {},
                "enabled": False,
                "last_synced_at": None,
            },
            {
                "id": 44,
                "account_id": 1,
                "provider": "drive",
                "remote_id": "root",
                "type": "folder",
                "path": "/",
                "options": {},
                "enabled": True,
                "last_synced_at": None,
            },
        ]

    monkeypatch.setattr("tldw_Server_API.app.core.External_Sources.connectors_service.list_sources", _fake_list_connector_sources)
    _FakeEmailDB.sync_state_by_source_key = {
        "11": {
            "cursor": "1001",
            "last_run_at": "2026-02-10T09:59:00+00:00",
            "last_success_at": "2026-02-10T09:59:30+00:00",
            "error_state": None,
            "retry_backoff_count": 0,
            "updated_at": "2026-02-10T09:59:30+00:00",
        },
        "22": {
            "cursor": "1002",
            "last_run_at": "2026-02-10T10:05:00+00:00",
            "last_success_at": "2026-02-10T09:00:00+00:00",
            "error_state": "quota_exceeded",
            "retry_backoff_count": 2,
            "updated_at": "2026-02-10T10:05:00+00:00",
        },
        "33": {
            "cursor": "1003",
            "last_run_at": "2026-02-10T10:10:00+00:00",
            "last_success_at": None,
            "error_state": "invalid_history_id",
            "retry_backoff_count": 0,
            "updated_at": "2026-02-10T10:10:00+00:00",
        },
    }

    response = email_search_client.get("/api/v1/email/sources")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 3
    items_by_id = {int(item["id"]): item for item in body["items"]}
    assert 44 not in items_by_id
    assert items_by_id[11]["sync"]["state"] == "healthy"
    assert items_by_id[22]["sync"]["state"] == "retrying"
    assert items_by_id[33]["sync"]["state"] == "failed"
    assert sorted(
        (entry["provider"], entry["source_key"], entry["tenant_id"])
        for entry in (_FakeEmailDB.last_sync_state_kwargs or [])
    ) == [
        ("gmail", "11", "7"),
        ("gmail", "22", "7"),
        ("gmail", "33", "7"),
    ]


def test_email_sources_endpoint_returns_404_when_sync_flag_disabled(
    email_search_client,
    monkeypatch,
):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", False)
    response = email_search_client.get("/api/v1/email/sources")
    assert response.status_code == 404


def test_email_source_sync_endpoint_queues_job(email_search_client, monkeypatch):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)
    captured: dict[str, object] = {}

    async def _fake_get_source_by_id(_db, user_id, source_id):
        captured["source_lookup"] = {"user_id": user_id, "source_id": source_id}
        return {
            "id": source_id,
            "provider": "gmail",
            "remote_id": "INBOX",
            "enabled": True,
        }

    async def _fake_create_import_job(user_id, source_id, *, request_id=None):
        captured["job_create"] = {
            "user_id": user_id,
            "source_id": source_id,
            "request_id": request_id,
        }
        return {
            "id": "job-123",
            "source_id": source_id,
            "type": "import",
            "status": "queued",
            "progress_pct": 0,
            "counts": {"processed": 0, "skipped": 0, "failed": 0},
        }

    monkeypatch.setattr("tldw_Server_API.app.core.External_Sources.connectors_service.get_source_by_id", _fake_get_source_by_id)
    monkeypatch.setattr("tldw_Server_API.app.core.External_Sources.connectors_service.create_import_job", _fake_create_import_job)

    response = email_search_client.post("/api/v1/email/sources/22/sync")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_id"] == 22
    assert body["provider"] == "gmail"
    assert body["status"] == "queued"
    assert body["job"]["id"] == "job-123"
    assert captured["source_lookup"] == {"user_id": 7, "source_id": 22}
    assert captured["job_create"]["user_id"] == 7
    assert captured["job_create"]["source_id"] == 22


def test_email_source_sync_endpoint_returns_404_for_missing_source(
    email_search_client,
    monkeypatch,
):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)

    async def _fake_get_source_by_id(_db, _user_id, _source_id):
        return None

    monkeypatch.setattr("tldw_Server_API.app.core.External_Sources.connectors_service.get_source_by_id", _fake_get_source_by_id)
    response = email_search_client.post("/api/v1/email/sources/999/sync")
    assert response.status_code == 404


def test_email_source_sync_endpoint_returns_400_for_non_gmail_source(
    email_search_client,
    monkeypatch,
):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)

    async def _fake_get_source_by_id(_db, _user_id, source_id):
        return {
            "id": source_id,
            "provider": "drive",
            "remote_id": "root",
            "enabled": True,
        }

    monkeypatch.setattr("tldw_Server_API.app.core.External_Sources.connectors_service.get_source_by_id", _fake_get_source_by_id)
    response = email_search_client.post("/api/v1/email/sources/12/sync")
    assert response.status_code == 400
