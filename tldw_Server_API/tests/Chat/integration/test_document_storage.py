"""Generated document storage through the mounted Chat API."""

import sqlite3

import pytest

from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService, DocumentType
from tldw_Server_API.tests._plugins.chat_fixtures import get_auth_headers

pytestmark = pytest.mark.integration
BASE = "/api/v1/chat/documents"
GENERATE = {
    "conversation_id": "absent",
    "document_type": "summary",
    "provider": "ollama",
    "model": "fixture-model",
}
INSERT = """
    INSERT INTO generated_documents
        (title, content, document_type, provider, model, generation_time_ms, token_count, created_at, metadata)
    VALUES ('title', 'body', ?, ?, ?, ?, ?, ?, ?)
"""


def _observe_connections(db, monkeypatch, *, authorize=None, trace=None):
    """Install SQLite callbacks on both the HTTP handler and generation worker connections."""
    get_connection = db.get_connection

    def observed():
        conn = get_connection()
        conn.set_authorizer(authorize)
        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(db, "get_connection", observed)


def test_statistics_includes_oldest_document_without_reading_bodies(authenticated_client, mock_chacha_db, monkeypatch):
    DocumentGeneratorService(mock_chacha_db)
    # Two models tie at 500. The alphabetical winner is older than its rival.
    rows = [("timeline", "old-provider", "third", 2004, 9, "2019-01-01", "{}")]
    rows += [("summary", "local", "a", 2, 3, "2020-01-01", "{}")] * 500
    rows += [("summary", "local", "z", 2, None, "2021-01-01", "{}")] * 500
    with mock_chacha_db.get_connection() as conn:
        conn.executemany(INSERT, rows)

    statements = []
    reads = set()

    def record_read(action, table, column, _db, _trigger):
        if action == sqlite3.SQLITE_READ and table == "generated_documents":
            reads.add(column)
        return sqlite3.SQLITE_OK

    _observe_connections(mock_chacha_db, monkeypatch, authorize=record_read, trace=statements.append)
    response = authenticated_client.get(f"{BASE}/statistics")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "total_documents": 1001,
        "by_type": {"summary": 1000, "timeline": 1},
        "by_provider": {"local": 1000, "old-provider": 1},
        "average_generation_time_ms": 4,
        "total_tokens_used": 1509,
        "last_generated": "2021-01-01T00:00:00",
        "most_used_model": "a",
    }
    assert any("COUNT(" in sql.upper() and "generated_documents" in sql for sql in statements)
    assert "model" in reads
    assert reads.isdisjoint({"content", "metadata"})


def test_empty_statistics(authenticated_client):
    response = authenticated_client.get(f"{BASE}/statistics")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "total_documents": 0,
        "by_type": {},
        "by_provider": {},
        "average_generation_time_ms": 0,
        "total_tokens_used": None,
        "last_generated": None,
        "most_used_model": None,
    }


@pytest.mark.parametrize("legacy", ["bad JSON", "[]", '"string"', "null", None])
def test_historical_metadata_keeps_neighbor_and_detail(authenticated_client, mock_chacha_db, legacy):
    DocumentGeneratorService(mock_chacha_db)
    common = ("summary", "local", "a", 1, None)
    with mock_chacha_db.get_connection() as conn:
        conn.executemany(
            INSERT,
            [
                (*common, "2020-01-01", '{"source":"chat"}'),
                (*common, "2021-01-01", legacy),
            ],
        )

    response = authenticated_client.get(BASE)
    assert response.status_code == 200, response.text
    page = response.json()
    assert page["total"] == 2
    assert [doc["metadata"] for doc in page["documents"]] == [{}, {"source": "chat"}]
    doc_id = page["documents"][0]["id"]
    detail = authenticated_client.get(f"{BASE}/{doc_id}")
    assert detail.status_code == 200, detail.text
    assert detail.json() == page["documents"][0]


@pytest.mark.parametrize(
    ("operation", "method", "path", "action", "table", "column", "detail"),
    [
        ("context", "post", "/generate", sqlite3.SQLITE_READ, "messages", "content", "Failed to generate document"),
        ("list", "get", "", sqlite3.SQLITE_READ, "generated_documents", "title", "Failed to list generated documents"),
        ("count", "get", "", sqlite3.SQLITE_READ, "generated_documents", "", "Failed to list generated documents"),
        (
            "detail",
            "get",
            "/1",
            sqlite3.SQLITE_READ,
            "generated_documents",
            "title",
            "Failed to get generated document",
        ),
        (
            "job",
            "get",
            "/jobs/missing",
            sqlite3.SQLITE_READ,
            "generation_jobs",
            "status",
            "Failed to get generation job status",
        ),
        (
            "delete",
            "delete",
            "/1",
            sqlite3.SQLITE_DELETE,
            "generated_documents",
            None,
            "Failed to delete generated document",
        ),
        (
            "statistics",
            "get",
            "/statistics",
            sqlite3.SQLITE_READ,
            "generated_documents",
            "model",
            "Failed to get generation statistics",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_storage_faults_are_server_errors(
    authenticated_client,
    mock_chacha_db,
    auth_token,
    monkeypatch,
    operation,
    method,
    path,
    action,
    table,
    column,
    detail,
):
    DocumentGeneratorService(mock_chacha_db)
    denied = []

    def deny_storage(sql_action, sql_table, sql_column, _db, _trigger):
        if (sql_action, sql_table, sql_column) == (action, table, column):
            denied.append(operation)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    _observe_connections(mock_chacha_db, monkeypatch, authorize=deny_storage)
    headers = get_auth_headers(auth_token, authenticated_client.csrf_token)
    kwargs = {"json": GENERATE} if method == "post" else {}
    response = getattr(authenticated_client, method)(BASE + path, headers=headers, **kwargs)
    assert denied
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": detail}


def test_available_empty_storage_preserves_missing_responses(authenticated_client, auth_token):
    listing = authenticated_client.get(BASE)
    assert listing.status_code == 200, listing.text
    assert listing.json()["documents"] == []
    assert listing.json()["total"] == 0
    assert authenticated_client.get(f"{BASE}/1").status_code == 404
    assert authenticated_client.get(f"{BASE}/jobs/missing").status_code == 404
    headers = get_auth_headers(auth_token, authenticated_client.csrf_token)
    assert authenticated_client.delete(f"{BASE}/1", headers=headers).status_code == 404
    response = authenticated_client.post(f"{BASE}/generate", json=GENERATE)
    assert response.status_code == 400, response.text
    assert "No messages found" in response.json()["detail"]


def test_existing_job_and_document_can_be_read_and_deleted(authenticated_client, mock_chacha_db, auth_token):
    service = DocumentGeneratorService(mock_chacha_db)
    job_id = service.create_generation_job("chat-1", DocumentType.SUMMARY, "local", "a", {})
    doc_id = service.create_manual_document(title="Meeting", content="Minutes", conversation_id="chat-1")

    job = authenticated_client.get(f"{BASE}/jobs/{job_id}")
    assert job.status_code == 200, job.text
    assert job.json()["job_id"] == job_id
    assert job.json()["status"] == "pending"
    assert job.json()["conversation_id"] == "chat-1"

    stats = authenticated_client.get(f"{BASE}/statistics")
    assert stats.status_code == 200, stats.text
    assert stats.json()["total_documents"] == 1
    assert stats.json()["total_tokens_used"] is None
    headers = get_auth_headers(auth_token, authenticated_client.csrf_token)
    deleted = authenticated_client.delete(f"{BASE}/{doc_id}", headers=headers)
    assert deleted.status_code == 200, deleted.text
    assert authenticated_client.get(f"{BASE}/{doc_id}").status_code == 404
