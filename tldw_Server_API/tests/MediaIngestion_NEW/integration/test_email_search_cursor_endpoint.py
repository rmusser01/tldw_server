"""Cursor API contract against real temporary SQLite storage."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import email as email_endpoint
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.tests.DB_Management.test_email_search_cursor import add_message
from tldw_Server_API.tests.DB_Management.test_email_search_cursor import cursor_db as cursor_db

pytestmark = pytest.mark.integration


@pytest.fixture()
def cursor_client(cursor_db, monkeypatch):
    monkeypatch.setitem(email_endpoint.settings, "EMAIL_OPERATOR_SEARCH_ENABLED", True)
    app = FastAPI()
    app.include_router(email_endpoint.router, prefix="/api/v1/email")
    app.dependency_overrides[get_media_db_for_user] = lambda: cursor_db
    add_message(cursor_db, "first")
    add_message(cursor_db, "second")
    with TestClient(app) as client:
        yield client


def test_email_cursor_api_traversal(cursor_client):
    first = cursor_client.get("/api/v1/email/search", params={"cursor": "", "limit": 1})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["pagination"]["mode"] == "cursor"
    assert body["has_more"] is True
    second = cursor_client.get("/api/v1/email/search", params={"cursor": body["next_cursor"], "limit": 1})
    assert second.status_code == 200, second.text
    assert [r["source_message_id"] for r in second.json()["items"]] == ["first"]
    assert second.json()["next_cursor"] is None
    assert second.json()["has_more"] is False


@pytest.mark.parametrize("params", [{"cursor": "bad"}, {"cursor": "", "offset": 1}])
def test_email_cursor_api_invalid_request_returns_400(cursor_client, params):
    response = cursor_client.get("/api/v1/email/search", params=params)
    assert response.status_code == 400, response.text


def test_email_cursor_api_keeps_offset_default(cursor_client):
    response = cursor_client.get("/api/v1/email/search", params={"limit": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pagination"]["mode"] == "offset"
    assert body["next_offset"] == 1
    assert "next_cursor" not in body


def test_email_cursor_api_rejects_query_change(cursor_client):
    first = cursor_client.get("/api/v1/email/search", params={"cursor": "", "limit": 1})
    response = cursor_client.get(
        "/api/v1/email/search",
        params={"cursor": first.json()["next_cursor"], "q": "subject:Other"},
    )
    assert response.status_code == 400, response.text


def test_search_and_detail_retain_their_snapshots_while_a_writer_commits(cursor_client, cursor_db, monkeypatch):
    message_id = cursor_db.search_email_messages(limit=1)[0][0]["email_message_id"]
    detail_db = MediaDatabase(db_path=cursor_db.db_path_str, client_id=cursor_db.client_id)
    other_app = FastAPI()
    other_app.include_router(email_endpoint.router, prefix="/api/v1/email")
    other_app.dependency_overrides[get_media_db_for_user] = lambda: detail_db
    count_read, detail_read, resume = Event(), Event(), Event()

    def pause_after(db, fragment, signal):
        fetch = db._fetchone_with_connection

        def fetch_then_pause(conn, sql, params):
            row = fetch(conn, sql, params)
            if fragment in sql and not signal.is_set():
                signal.set()
                assert resume.wait(10)
            return row

        monkeypatch.setattr(db, "_fetchone_with_connection", fetch_then_pause)

    pause_after(cursor_db, "AS total", count_read)
    pause_after(detail_db, "WHERE em.id =", detail_read)
    try:
        with TestClient(other_app) as detail_client, ThreadPoolExecutor(max_workers=2) as pool:
            search = pool.submit(cursor_client.get, "/api/v1/email/search")
            try:
                assert count_read.wait(5)
                detail = pool.submit(detail_client.get, f"/api/v1/email/messages/{message_id}")
                assert detail_read.wait(5), "detail could not start while the search held its count snapshot"
                with closing(sqlite3.connect(cursor_db.db_path_str, timeout=0)) as writer:
                    writer.execute("DELETE FROM email_messages WHERE id = ?", (message_id,))
                    writer.commit()
            finally:
                resume.set()
            response = search.result()
            assert response.status_code == detail.result().status_code == 200
            assert response.json()["pagination"]["total"] == len(response.json()["items"]) == 2
            assert detail_client.get(f"/api/v1/email/messages/{message_id}").status_code == 404
            assert cursor_client.get("/api/v1/email/search").json()["pagination"]["total"] == 1
    finally:
        detail_db.close_connection()
