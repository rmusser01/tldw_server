"""Public notification pages apply workspace and recipient visibility before pagination."""

from collections.abc import Iterator
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.api.v1.schemas.claims_schemas import ClaimNotificationResponse
from tldw_Server_API.app.core.AuthNZ.permissions import CLAIMS_REVIEW
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Claims_Extraction import claims_service
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@pytest.fixture()
def db(tmp_path) -> Iterator[MediaDatabase]:
    database = MediaDatabase(db_path=str(tmp_path / "notifications.db"), client_id="42")
    try:
        yield database
    finally:
        database.close_connection()


def client_for(db: MediaDatabase, roles: list[str], user_id: int | None = 42) -> TestClient:
    principal = AuthPrincipal(kind="user", user_id=user_id, roles=roles, permissions=[CLAIMS_REVIEW])
    app = FastAPI()
    app.include_router(claims.router)
    app.dependency_overrides[claims.get_auth_principal] = lambda: principal
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=42, roles=roles)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: db
    return TestClient(app)


def seed_visibility(db: MediaDatabase) -> None:
    # All timestamps tie. A non-admin in groups A and B can see ids 6, 5, 4, 1.
    for row_id, owner, user, group, kind in [
        (1, "42", "42", None, "first"),
        (2, "42", "77", None, "other"),
        (3, "43", "42", "A", "other-owner"),
        (4, "42", None, "A", "group"),
        (5, "42", "77", "B", "group"),
        (6, "42", "42", "A", "both"),
        (7, "42", None, "a", "wrong-case"),
        (8, "42", None, "", "no-recipient"),
    ]:
        db.execute_query(
            "INSERT INTO claims_notifications "
            "(id, user_id, target_user_id, target_review_group, kind, payload_json, created_at, resource_type, resource_id) "
            "VALUES (?, ?, ?, ?, ?, '{}', '2026-01-01T00:00:00Z', 'claim', 'c1')",
            (row_id, owner, user, group, kind),
            commit=True,
        )


def test_review_roles_and_recipient_page_before_digest_counts_and_ack(db):
    seed_visibility(db)
    db.execute_query(
        "WITH RECURSIVE seq(n) AS (VALUES(101) UNION ALL SELECT n + 1 FROM seq WHERE n < 250) "
        "INSERT INTO claims_notifications (id, user_id, target_review_group, kind, payload_json, created_at) "
        "SELECT n, '42', 'unassigned', 'other', '{}', '2026-01-01T00:00:00Z' FROM seq",
        commit=True,
    )
    with client_for(db, ["A", "B", ""]) as client:
        page = {"limit": 2, "offset": 1, "delivered": "false"}
        listed = client.get("/claims/notifications", params=page)
        assert listed.status_code == 200, listed.text
        assert [row["id"] for row in listed.json()] == [5, 4]
        digest = client.get("/claims/notifications/digest", params={**page, "include_items": True, "ack": True})
        assert digest.status_code == 200, digest.text
        body = digest.json()
        assert body["notifications"] == listed.json()
        assert (body["total"], body["has_more"], body["next_offset"]) == (2, True, 3)
        assert body["counts_by_kind"] == {"group": 2}
        assert body["counts_by_target_user"] == {"77": 1}
        assert body["counts_by_review_group"] == {"A": 1, "B": 1}
        delivered = db.execute_query("SELECT id FROM claims_notifications WHERE delivered_at IS NOT NULL ORDER BY id")
        assert [row["id"] for row in delivered.fetchall()] == [4, 5]


def test_admin_and_explicit_filters_retain_their_existing_scope(db):
    seed_visibility(db)
    filters = {"resource_type": "claim", "resource_id": "c1", "target_review_group": "A"}
    with client_for(db, ["A", "B"]) as reviewer:
        assert reviewer.get("/claims/notifications", params={"target_user_id": "77"}).status_code == 403
        assert reviewer.get("/claims/notifications/digest", params={"user_id": 43}).status_code == 403
        own = reviewer.get("/claims/notifications", params={**filters, "target_user_id": "42"})
        assert [r["id"] for r in own.json()] == [6]
        # Digest accepts the user filter, intersecting it with the same recipient visibility.
        other = reviewer.get("/claims/notifications/digest", params={"target_user_id": "77", "include_items": True})
        assert [r["id"] for r in other.json()["notifications"]] == [5]
    with client_for(db, ["admin"]) as admin:
        all_rows = admin.get("/claims/notifications").json()
        assert [r["id"] for r in all_rows] == [8, 7, 6, 5, 4, 2, 1]
        matching = admin.get("/claims/notifications", params={"target_user_id": "77"}).json()
        assert [r["id"] for r in matching] == [5, 2]
    with client_for(db, [], user_id=None) as no_recipient:
        assert no_recipient.get("/claims/notifications").json() == []


def test_max_offset_and_digest_size_use_one_bounded_sql_read(db, monkeypatch):
    db.execute_query(
        "WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n + 1 FROM seq WHERE n < 102001) "
        "INSERT INTO claims_notifications (id, user_id, target_user_id, kind, payload_json, created_at) "
        "SELECT n, '42', '42', 'review', '{}', '2026-01-01T00:00:00Z' FROM seq",
        commit=True,
    )
    original = db.execute_query
    page_reads = []

    def observe_page(sql, params=(), **kwargs):
        if sql.lstrip().startswith("SELECT") and "FROM claims_notifications" in sql:
            assert not page_reads, "fetched multiple notification pages for one public request"
            page_reads.append(params[-2:])
        return original(sql, params, **kwargs)

    monkeypatch.setattr(db, "execute_query", observe_page)
    with client_for(db, []) as client:
        listed = client.get("/claims/notifications", params={"offset": 100000, "limit": 1})
        assert [row["id"] for row in listed.json()] == [2001]
        assert page_reads == [(1, 100000)]
        page_reads.clear()
        digest = client.get("/claims/notifications/digest", params={"offset": 100000, "limit": 2000})
        assert digest.status_code == 200, digest.text
        assert (digest.json()["total"], digest.json()["has_more"]) == (2000, True)
        assert page_reads == [(2001, 100000)]


def test_database_timestamps_round_trip_through_the_notification_response():
    timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc)
    row = {
        "id": 1,
        "user_id": "42",
        "kind": "review",
        "payload_json": "{}",
        "created_at": timestamp,
        "delivered_at": timestamp,
    }
    response = ClaimNotificationResponse.model_validate(claims_service._normalize_notification_row(row))
    assert (response.created_at, response.delivered_at) == (timestamp.isoformat(), timestamp.isoformat())


def test_postgres_recipient_page_and_workspace_scope(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(db_path=":memory:", client_id="42", backend=backend)
    try:
        seed_visibility(db)
        with client_for(db, ["A", "B"]) as client:
            page = client.get("/claims/notifications/digest", params={"include_items": True, "limit": 2, "offset": 1})
            assert page.status_code == 200, page.text
            assert [row["id"] for row in page.json()["notifications"]] == [5, 4]
            assert page.json()["has_more"]
    finally:
        db.close_connection()
