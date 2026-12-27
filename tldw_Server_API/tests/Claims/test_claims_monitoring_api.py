import json
import os
import tempfile
from collections.abc import AsyncGenerator, Iterator
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.core.AuthNZ.permissions import CLAIMS_ADMIN
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Claims_Extraction import claims_notifications, claims_service
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


def _principal_override_admin():


    async def _override(request=None):
        principal = AuthPrincipal(
            kind="user",
            user_id=1,
            api_key_id=None,
            subject="admin",
            token_type="access",
            jti=None,
            roles=["admin"],
            permissions=[CLAIMS_ADMIN],
            is_admin=True,
            org_ids=[],
            team_ids=[],
        )
        if request is not None:
            try:
                request.state.auth = AuthContext(
                    principal=principal,
                    ip=None,
                    user_agent=None,
                    request_id=None,
                )
            except Exception:
                _ = None
        return principal

    return _override


def _seed_monitoring_db() -> str:


    tmpdir = tempfile.mkdtemp(prefix="claims_monitoring_")
    db_path = os.path.join(tmpdir, "media.db")
    db = MediaDatabase(db_path=db_path, client_id="1")
    db.initialize_db()
    db.close_connection()
    return db_path


def test_claims_monitoring_config_and_alerts():


    from tldw_Server_API.app.main import app as fastapi_app

    class _User:
        def __init__(self) -> None:
            self.id = 1
            self.username = "tester"
            self.is_admin = True

    async def _override_user():
        return _User()

    db_path = _seed_monitoring_db()

    async def _override_db() -> AsyncGenerator[MediaDatabase, None]:
        override_db = MediaDatabase(db_path=db_path, client_id="1")
        try:
            yield override_db
        finally:
            try:
                override_db.close_connection()
            except Exception:
                _ = None

    fastapi_app.dependency_overrides[get_auth_principal] = _principal_override_admin()
    fastapi_app.dependency_overrides[get_request_user] = _override_user
    fastapi_app.dependency_overrides[get_media_db_for_user] = _override_db

    try:
        with TestClient(fastapi_app) as client:
            r = client.get("/api/v1/claims/monitoring/config")
            assert r.status_code == 200, r.text
            data = r.json()
            assert "threshold_ratio" in data

            payload = {
                "threshold_ratio": 0.4,
                "baseline_ratio": 0.1,
                "enabled": True,
            }
            r2 = client.patch("/api/v1/claims/monitoring/config", json=payload)
            assert r2.status_code == 200, r2.text
            data2 = r2.json()
            assert data2["enabled"] is True
            assert float(data2["threshold_ratio"]) == 0.4

            alert_payload = {
                "name": "Threshold breach",
                "alert_type": "threshold_breach",
                "channels": {"webhook": True},
                "threshold_ratio": 0.6,
                "webhook_url": "https://example.com/webhook",
                "email_recipients": ["alerts@example.com"],
            }
            r3 = client.post("/api/v1/claims/alerts", json=alert_payload)
            assert r3.status_code == 200, r3.text
            alert = r3.json()
            assert alert["threshold_ratio"] == 0.6
            alert_id = int(alert["id"])

            r4 = client.get("/api/v1/claims/alerts")
            assert r4.status_code == 200, r4.text
            assert any(int(item["id"]) == alert_id for item in r4.json())

            r5 = client.patch(
                f"/api/v1/claims/alerts/{alert_id}",
                json={"enabled": False, "channels": {"webhook": True}},
            )
            assert r5.status_code == 200, r5.text
            assert r5.json()["enabled"] is False

            r6 = client.delete(f"/api/v1/claims/alerts/{alert_id}")
            assert r6.status_code == 200, r6.text
    finally:
        fastapi_app.dependency_overrides.pop(get_auth_principal, None)
        fastapi_app.dependency_overrides.pop(get_request_user, None)
        fastapi_app.dependency_overrides.pop(get_media_db_for_user, None)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def claims_db(request, tmp_path) -> Iterator[MediaDatabase]:
    """Media database on each supported backend."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = MediaDatabase(db_path=":memory:", client_id="1", backend=backend)
    else:
        db = MediaDatabase(db_path=str(tmp_path / "monitoring.db"), client_id="1")
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def claims_client(claims_db) -> Iterator[TestClient]:
    """Claims router on the media database; a response that fails validation raises its error."""
    app = FastAPI()
    app.include_router(claims.router)
    app.dependency_overrides[get_auth_principal] = _principal_override_admin()
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1, username="tester", is_admin=True)
    app.dependency_overrides[get_media_db_for_user] = lambda: claims_db
    with TestClient(app) as client:
        yield client


def _assert_stored_timestamps(
    body: dict[str, Any], stored: dict[str, Any], fields: tuple[str, ...] = ("created_at", "updated_at")
) -> None:
    """SQLite text passes through unchanged; a PostgreSQL datetime becomes lossless ISO 8601."""
    for field in fields:
        if isinstance(stored[field], datetime):
            assert datetime.fromisoformat(body[field]) == stored[field]
        else:
            assert body[field] == stored[field]


def test_monitoring_config_responses_carry_stored_timestamps(claims_client, claims_db):
    url = "/claims/monitoring/config"
    responses = [
        claims_client.get(url),  # Creates the row from the defaults.
        claims_client.patch(url, json={"threshold_ratio": 0.4, "baseline_ratio": 0.1}),
        claims_client.get(url),
    ]
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert responses[1].json() == responses[2].json()
    assert responses[1].json()["threshold_ratio"] == pytest.approx(0.4)
    _assert_stored_timestamps(responses[2].json(), claims_db.get_claims_monitoring_settings("1"))


def test_first_config_patch_without_recipients_saves_none(claims_client, claims_db):
    url = "/claims/monitoring/config"
    patched = claims_client.patch(url, json={"webhook_url": "https://example.com/hook"})
    assert patched.status_code == 200
    assert patched.json()["webhook_url"] == "https://example.com/hook"
    assert patched.json()["email_recipients"] == []
    assert claims_db.get_claims_monitoring_settings("1")["email_recipients"] is None


def test_recipients_saved_as_an_empty_postgres_array_are_no_recipients(claims_client, claims_db):
    # Earlier versions stored "{}" on PostgreSQL when the first PATCH named no recipients.
    claims_db.upsert_claims_monitoring_settings(user_id="1", webhook_url="https://example.com/hook", email_recipients="{}")
    config = claims_client.get("/claims/monitoring/config")
    assert config.status_code == 200
    assert config.json()["email_recipients"] == []
    channels = claims_notifications._normalize_review_channels(claims_db.get_claims_monitoring_settings("1"))
    assert channels == {"slack": False, "webhook": True, "email": False}


def test_alert_responses_carry_stored_timestamps(claims_client, claims_db):
    url = "/claims/alerts"
    created = claims_client.post(
        url,
        json={
            "name": "Threshold breach",
            "alert_type": "threshold_breach",
            "channels": {"webhook": True},
            "webhook_url": "https://example.com/webhook",
        },
    )
    alert_id = claims_db.list_claims_monitoring_alerts("1")[0]["id"]
    updated = claims_client.patch(f"{url}/{alert_id}", json={"enabled": False})
    listed = claims_client.get(url)
    assert [r.status_code for r in (created, updated, listed)] == [200, 200, 200]
    assert created.json()["id"] == alert_id
    assert listed.json() == [updated.json()]
    _assert_stored_timestamps(updated.json(), claims_db.get_claims_monitoring_alert(alert_id))


def _add_clusters(db: MediaDatabase, *cluster_ids: int) -> None:
    now = db._get_current_utc_timestamp_str()
    for cluster_id in cluster_ids:
        db.execute_query(
            "INSERT INTO claim_clusters (id, user_id, canonical_claim_text, created_at, updated_at) "
            "VALUES (?, '1', 'The telescope is named Selene.', ?, ?)",
            (cluster_id, now, now),
            commit=True,
        )


def _add_claim(db: MediaDatabase) -> int:
    media_id, _, _ = db.add_media_with_keywords(
        title="Source", media_type="text", content="The telescope is named Selene.", keywords=None, owner_user_id=1
    )
    db.upsert_claims(
        [
            {
                "media_id": media_id,
                "chunk_index": 0,
                "claim_text": "The telescope is named Selene.",
                "extractor": "manual",
                "extractor_version": "v1",
                "chunk_hash": "source",
            }
        ]
    )
    return int(db.get_claims_by_media(media_id, limit=1)[0]["id"])


def _add_extractor_metrics(db: MediaDatabase) -> dict[str, Any]:
    # Yesterday stays inside the dashboard window if the test runs across midnight.
    report_date = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    db.execute_query(
        "INSERT INTO claims_review_extractor_metrics_daily (user_id, report_date, extractor, extractor_version) "
        "VALUES ('1', ?, 'manual', 'v1')",
        (report_date,),
        commit=True,
    )
    return db.list_claims_review_extractor_metrics_daily(user_id="1")[0]


def test_created_cluster_link_carries_stored_timestamp(claims_client, claims_db):
    _add_clusters(claims_db, 1, 2)
    created = claims_client.post("/claims/clusters/1/links", json={"child_cluster_id": 2, "relation_type": "related"})
    assert created.status_code == 200, created.text
    stored = claims_db.list_claim_cluster_links(cluster_id=1, direction="outbound")[0]
    _assert_stored_timestamps(created.json(), stored, ("created_at",))


def test_listed_cluster_links_carry_stored_timestamps(claims_client, claims_db):
    _add_clusters(claims_db, 1, 2)
    claims_db.create_claim_cluster_link(parent_cluster_id=1, child_cluster_id=2, relation_type="related")
    listed = claims_client.get("/claims/clusters/1/links")
    assert listed.status_code == 200, listed.text
    stored = claims_db.list_claim_cluster_links(cluster_id=1, direction="outbound")[0]
    _assert_stored_timestamps(listed.json()[0], stored, ("created_at",))


def test_review_metrics_carry_stored_timestamps(claims_client, claims_db):
    stored = _add_extractor_metrics(claims_db)
    response = claims_client.get("/claims/review/metrics")
    assert response.status_code == 200, response.text
    _assert_stored_timestamps(response.json()["items"][0], stored)


@pytest.mark.parametrize("claims_db", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_review_metrics_accept_the_date_column_of_upgraded_databases(claims_client, claims_db):
    # The PostgreSQL ensure step once created report_date as DATE; fresh databases create TEXT.
    claims_db.execute_query(
        "ALTER TABLE claims_review_extractor_metrics_daily ALTER COLUMN report_date TYPE DATE USING report_date::date",
        commit=True,
    )
    stored = _add_extractor_metrics(claims_db)
    response = claims_client.get("/claims/review/metrics")
    assert response.status_code == 200, response.text
    assert response.json()["items"][0]["report_date"] == stored["report_date"].isoformat()


def test_dashboard_carries_stored_timestamps(claims_client, claims_db):
    stored_metrics = _add_extractor_metrics(claims_db)
    _add_clusters(claims_db, 1)
    _add_claim(claims_db)
    claims_db.execute_query("UPDATE claims SET claim_cluster_id = 1, review_status = 'flagged'", commit=True)
    response = claims_client.get("/claims/analytics/dashboard")
    assert response.status_code == 200, response.text
    body = response.json()
    _assert_stored_timestamps(body["review_extractor_metrics"][0], stored_metrics)
    stored_cluster = claims_db.get_claim_cluster(1)
    _assert_stored_timestamps(body["clusters"]["top_clusters"][0], stored_cluster, ("updated_at",))
    _assert_stored_timestamps(body["clusters"]["hotspots"][0], stored_cluster, ("updated_at",))


def test_review_webhook_sends_stored_timestamps(claims_db, monkeypatch):
    received: list[dict[str, Any]] = []

    def receive(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return httpx.Response(200)

    def fetch(*, method, url, client, headers, json, **_kwargs):
        # The real client still encodes the payload; only the egress policy and the network are left out.
        return client.request(method, url, headers=headers, json=json)

    from tldw_Server_API.app.core import http_client

    transport = httpx.MockTransport(receive)
    real_create_client = http_client.create_client
    monkeypatch.setattr(
        http_client,
        "create_client",
        lambda **kwargs: real_create_client(transport=transport, **kwargs),
    )
    monkeypatch.setattr(http_client, "fetch", fetch)
    monkeypatch.setattr(claims_notifications.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(claims_notifications, "managed_media_database", lambda **_: nullcontext(claims_db))
    claims_db.upsert_claims_monitoring_settings(user_id="1", webhook_url="https://example.com/webhook", enabled=True)
    stored = claims_db.insert_claim_notification(user_id="1", kind="review_update", payload_json="{}")

    result = claims_notifications.deliver_claim_review_notifications_now(
        db_path="unused", owner_user_id="1", notification_ids=[stored["id"]]
    )

    assert result["outcome"] == "ok", result
    assert len(received) == 1
    _assert_stored_timestamps(received[0]["notifications"][0], stored, ("created_at",))


def test_reviewing_a_claim_notifies_with_stored_timestamp(claims_client, claims_db, monkeypatch):
    dispatched: list[int] = []
    monkeypatch.setattr(
        claims_service,
        "_enqueue_or_dispatch_claim_review_notifications",
        lambda *, notification_ids, **_kwargs: dispatched.extend(notification_ids),
    )
    claim_id = _add_claim(claims_db)

    response = claims_client.patch(f"/claims/{claim_id}/review", json={"status": "approved", "review_version": 1})

    assert response.status_code == 200, response.text
    assert len(dispatched) == 1
    payload = json.loads(claims_db.get_claim_notification(dispatched[0])["payload_json"])
    _assert_stored_timestamps(payload, claims_db.get_claim_with_media(claim_id), ("reviewed_at",))
