"""Exercise the RAG producer and the Claims request and scheduler consumers."""

import asyncio
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Claims_Extraction import claims_service
from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.RAG.rag_service.post_generation_verifier import PostGenerationVerifier


def _verify(owner, at, *, supported, refuted=0, nei=0):
    """Use the verifier's real, provider-free path for already verified claims."""
    with patch.object(time, "time", return_value=at):
        outcome = asyncio.run(
            PostGenerationVerifier(max_retries=0).verify_and_maybe_fix(
                query="question",
                answer="answer",
                base_documents=[],
                user_id=owner,
                existing_claims=[],
                existing_summary={"supported": supported, "refuted": refuted, "nei": nei},
            )
        )
    assert outcome.total_claims == supported + refuted + nei


@contextmanager
def _client(owner):
    db = MediaDatabase(get_user_media_db_path(owner), client_id=str(owner))
    app = FastAPI()
    app.include_router(claims.router)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: db
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=owner)
    app.dependency_overrides[claims.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=owner, roles=["admin"]
    )
    try:
        with TestClient(app) as client:
            yield client
    finally:
        db.close_connection()


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(claims_service.settings, "CLAIMS_MONITORING_ENABLED", True)
    for owner in (31, 32, 33):
        db = MediaDatabase(get_user_media_db_path(owner), client_id=str(owner))
        try:
            db.create_claims_monitoring_alert(
                user_id=str(owner),
                name="Unsupported claims",
                alert_type="threshold_breach",
                threshold_ratio=0.6,
                channels_json='{"email": true}',
                email_recipients="ops@example.test",
            )
        finally:
            db.close_connection()
    return int(time.time())


@pytest.mark.integration
def test_dashboard_and_alerts_use_only_the_target_workspace(library, monkeypatch):
    _verify("31", library - 60, supported=1)
    _verify("31", library - 60, supported=0, refuted=2, nei=1)
    _verify("31", library - 120, supported=8)
    _verify("32", library - 5, supported=12)
    _verify(None, library - 5, supported=0, refuted=3)
    # The completed window excludes the open second and its future.
    _verify("32", library, supported=0, refuted=100)
    _verify("31", library + 5, supported=100)
    dispatched = []
    monkeypatch.setattr(
        claims_service,
        "_enqueue_or_dispatch_claim_alert_delivery",
        lambda **kwargs: dispatched.append(kwargs["owner_user_id"]),
    )
    with patch.object(time, "time", return_value=library):
        for owner, window, baseline, triggered in [
            (31, 0.75, 0.25, True),
            (32, 0.0, 0.0, False),
            (33, None, None, False),
        ]:
            with _client(owner) as client:
                params = {"window_sec": 60, "baseline_sec": 120}
                dashboard = client.get("/claims/analytics/dashboard", params=params)
                assert dashboard.status_code == 200, dashboard.text
                assert dashboard.json()["unsupported_ratios"] == {
                    **params,
                    "window_ratio": window,
                    "baseline_ratio": baseline,
                }
                alert = client.post("/claims/alerts/evaluate", params=params)
                assert alert.status_code == 200, alert.text
                assert alert.json()["results"][0]["triggered"] is triggered
        with _client(32) as client:
            target = client.post("/claims/alerts/evaluate", params={**params, "user_id": 31})
            assert target.status_code == 200, target.text
            assert target.json()["ratios"] == {"window_ratio": 0.75, "baseline_ratio": 0.25}
            assert target.json()["results"][0]["triggered"]
    assert dispatched == ["31", "31"]


def _scheduler_snapshot(owner, end):
    db = MediaDatabase(get_user_media_db_path(owner), client_id=str(owner))
    try:
        with (
            patch.object(time, "time", return_value=end),
            patch.dict(claims_service.settings, {"CLAIMS_MONITORING_ENABLED": False}),
        ):
            return claims_service.evaluate_claims_alerts_for_scheduler(
                target_user_id=str(owner),
                window_sec=60,
                baseline_sec=120,
                db=db,
            )["ratios"]
    finally:
        db.close_connection()


@pytest.mark.integration
def test_restarted_scheduler_reads_the_same_closed_window_as_http(library, monkeypatch):
    monkeypatch.setitem(claims_service.settings, "CLAIMS_MONITORING_ENABLED", False)
    _verify("31", library - 120, supported=2)
    _verify("31", library - 45, supported=1)
    _verify("31", library - 5, supported=0, refuted=3)
    with patch.object(time, "time", return_value=library), _client(31) as client:
        response = client.post("/claims/alerts/evaluate", params={"window_sec": 60, "baseline_sec": 120})
        assert response.status_code == 200, response.text
        request_ratios = response.json()["ratios"]
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as workers:
        scheduler_ratios = workers.submit(_scheduler_snapshot, 31, library).result(timeout=90)
    assert scheduler_ratios == request_ratios == {"window_ratio": 0.75, "baseline_ratio": 0.5}


@pytest.mark.integration
@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_shared_store_pairs_concurrent_counts_in_one_owner_second(engine, request, tmp_path):
    from tldw_Server_API.app.core.DB_Management.media_db.verification_counts import (
        add_verification_counts,
        verification_ratios,
    )
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    db = MediaDatabase(str(tmp_path / "counts.db"), client_id="31", backend=backend)
    try:

        def record(owner, checked, unsupported):
            with scoped_context(user_id=int(owner), is_admin=False):
                add_verification_counts(db, owner, 100, checked, unsupported)

        with ThreadPoolExecutor(max_workers=4) as workers:
            writes = [workers.submit(record, "31", 3, 2) for _ in range(6)]
            writes.append(workers.submit(record, "32", 4, 0))
            for write in writes:
                write.result(timeout=30)
        with scoped_context(user_id=31, is_admin=False):
            rows = db.execute_query(
                "SELECT checked_count, unsupported_count FROM claims_verification_counts WHERE owner_user_id = ?",
                ("31",),
            ).fetchall()
            assert [(row["checked_count"], row["unsupported_count"]) for row in rows] == [(18, 12)]
            assert verification_ratios(db, "31", 60, 5, end=110) == {"window_ratio": 2 / 3, "baseline_ratio": None}
            if engine == "postgres":
                visible = db.execute_query("SELECT DISTINCT owner_user_id FROM claims_verification_counts").fetchall()
                assert [row["owner_user_id"] for row in visible] == ["31"]
                assert verification_ratios(db, "32", 60, 60, end=110)["window_ratio"] is None
        with scoped_context(user_id=32, is_admin=False):
            assert verification_ratios(db, "32", 60, 60, end=110) == {"window_ratio": 0.0, "baseline_ratio": 0.0}
    finally:
        db.close_connection()


@pytest.mark.integration
def test_existing_sqlite_workspace_acquires_counts_and_preserves_global_telemetry(library, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
        reset_schema_verification_cache,
    )
    from tldw_Server_API.app.core.Metrics import metrics_manager

    db = MediaDatabase(get_user_media_db_path(31), client_id="31")
    with db.transaction() as conn:
        conn.execute("DROP TABLE claims_verification_counts")
    db.close_connection()
    # Model the upgrade from a process that used the old schema.
    reset_schema_verification_cache()
    samples = []
    monkeypatch.setattr(
        metrics_manager, "increment_counter", lambda name, count, **kwargs: samples.append((name, count))
    )
    _verify("31", library - 2, supported=2, nei=1)
    _verify(None, library - 2, supported=3)
    assert samples == [
        ("rag_total_claims_checked_total", 3),
        ("rag_unsupported_claims_total", 1),
        ("rag_total_claims_checked_total", 3),
    ]
    assert _scheduler_snapshot(31, library) == {"window_ratio": 1 / 3, "baseline_ratio": 1 / 3}
