"""Regression tests for retro Admin, Billing, Orgs, DSR, Usage, and Settings fixes (TASK-17900)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.schemas.org_team_schemas import OrganizationWatchlistsSettingsUpdate
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.migrations import (
    ensure_authnz_tables,
    get_authnz_migrations,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos import admin_settings_repository
from tldw_Server_API.app.core.AuthNZ.repos.billing_repo import AuthnzBillingRepo
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import (
    AuthnzDataSubjectRequestsRepo,
)
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management import postgres_auth_catalog
from tldw_Server_API.app.services import (
    admin_data_subject_requests_service,
    admin_orgs_service,
    admin_scope_service,
    admin_settings_service,
    admin_usage_service,
)
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.unit


# --- PR #4698: admin_usage_service date/datetime validation returns 422 ---


@pytest.mark.parametrize("bad_date", ["", "   ", "not-a-date", "2026-13-45"])
def test_daily_filter_rejects_malformed_or_blank_dates_with_422(bad_date: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        admin_usage_service._daily_filter(False, None, bad_date, None)
    assert exc_info.value.status_code == 422

    with pytest.raises(HTTPException) as exc_info:
        admin_usage_service._daily_filter(True, None, None, bad_date)
    assert exc_info.value.status_code == 422


@pytest.mark.parametrize("bad_ts", ["", "   ", "not-a-timestamp"])
def test_llm_filter_rejects_malformed_or_blank_timestamps_with_422(bad_ts: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        admin_usage_service._llm_filter(False, None, bad_ts, None)
    assert exc_info.value.status_code == 422

    with pytest.raises(HTTPException) as exc_info:
        admin_usage_service._llm_filter(True, None, None, bad_ts)
    assert exc_info.value.status_code == 422


# --- PR #4693: admin_orgs_service Watchlists no-op PATCH parity & non-boolean handling ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"watchlists": {"require_include_default": "not-a-bool"}}, None),
        ({"watchlists": {"require_include_default": "true"}}, None),
        ({"watchlists": {"require_include_default": {"bad": 1}}}, None),
        ({"watchlists_require_include_default": True}, True),
        ({"watchlists": {}, "watchlists_require_include_default": False}, False),
    ],
)
async def test_watchlists_noop_patch_matches_get_without_500(
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict,
    expected: bool | None,
) -> None:
    monkeypatch.setattr(admin_scope_service, "enforce_admin_org_access", AsyncMock())
    raw = json.dumps(metadata)

    class _FakeCursor:
        async def fetchone(self):
            return (raw,)

    class _FakeDB:
        async def execute(self, *_args, **_kwargs):
            return _FakeCursor()

    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"], is_admin=True)
    db = _FakeDB()

    got = await admin_orgs_service.get_org_watchlists_settings(10, principal=principal, db=db)
    patched = await admin_orgs_service.update_org_watchlists_settings(
        10,
        OrganizationWatchlistsSettingsUpdate(require_include_default=None),
        principal=principal,
        db=db,
    )
    assert got.require_include_default is expected
    assert patched.require_include_default is expected


# --- PR #4692: router time indexes are a versioned AuthNZ migration ---


def test_router_time_indexes_registered_as_versioned_migration(tmp_path: Path) -> None:
    migrations = get_authnz_migrations()
    versions = [m.version for m in migrations]
    assert 115 in versions
    db_path = tmp_path / "auth.db"
    ensure_authnz_tables(db_path)
    conn = sqlite3.connect(db_path)
    try:
        idx_names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }
        assert "idx_llm_usage_log_router_time" in idx_names
        assert "idx_llm_usage_log_router_key_time" in idx_names
        applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
        assert 115 in applied

        # Simulate upgrading a pre-115 database where the indexes were not yet installed.
        conn.execute("DROP INDEX idx_llm_usage_log_router_time")
        conn.execute("DROP INDEX idx_llm_usage_log_router_key_time")
        conn.execute("DELETE FROM schema_migrations WHERE version = 115")
        conn.commit()
    finally:
        conn.close()

    ensure_authnz_tables(db_path)
    conn2 = sqlite3.connect(db_path)
    try:
        idx_names = {
            row[0]
            for row in conn2.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }
        assert "idx_llm_usage_log_router_time" in idx_names
        assert "idx_llm_usage_log_router_key_time" in idx_names
        applied = {row[0] for row in conn2.execute("SELECT version FROM schema_migrations").fetchall()}
        assert 115 in applied
    finally:
        conn2.close()


# --- PR #4686: billing_repo.list_subscription_analytics logs exceptions before re-raising ---


@pytest.mark.asyncio
async def test_billing_repo_list_subscription_analytics_logs_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[str] = []

    class _BoomPool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    raise RuntimeError("db down")

                async def __aexit__(self_inner, *_a):
                    return False

            return _Ctx()

    from tldw_Server_API.app.core.AuthNZ.repos import billing_repo as billing_mod

    monkeypatch.setattr(billing_mod.logger, "exception", lambda msg, *a, **kw: logged.append(str(msg)))
    repo = AuthnzBillingRepo(cast(Any, _BoomPool()))
    with pytest.raises(RuntimeError, match="db down"):
        await repo.list_subscription_analytics()
    assert logged and "Failed to list subscription analytics" in logged[0]


# --- PR #4664: DSR intake_scope impersonation & immutable intake notes replay ---


@pytest.mark.asyncio
async def test_dsr_intake_scope_distinguishes_impersonation_and_replay_survives_notes_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "dsr.db"
    ensure_authnz_tables(db_path)
    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{db_path}"))
    await pool.initialize()
    try:
        admin_uid = await ensure_test_user(pool, "dsr-admin", role="admin")
        target_uid = await ensure_test_user(pool, "dsr-target", role="user")
        repo = AuthnzDataSubjectRequestsRepo(pool)
        await repo.ensure_schema()
        monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=None))

        users_repo = SimpleNamespace(get_user_by_id=AsyncMock(return_value={"id": admin_uid}))
        preview = {
            "requester_identifier": "user@example.com",
            "resolved_user_id": target_uid,
            "selected_categories": ["notes"],
            "summary": [],
            "coverage_metadata": {"source": "test"},
        }
        direct = AuthPrincipal(kind="user", user_id=admin_uid, roles=["admin"], is_admin=True)
        impersonated = AuthPrincipal(
            kind="user", user_id=admin_uid, roles=["admin"], is_admin=True, impersonation=True, impersonated_by=99
        )

        created = await admin_data_subject_requests_service.record_data_subject_request(
            client_request_id="req-1",
            requester_identifier="user@example.com",
            request_type="erasure",
            categories=["notes"],
            notes="initial request note",
            principal=direct,
            users_repo=users_repo,
            requests_repo=repo,
            preview=preview,
        )
        assert "_intake_notes_v1" not in created["coverage_metadata"]
        assert "_intake_scope_v1" not in created["coverage_metadata"]

        # Simulate execute_dsr_erasure checkpointing failure and legacy notes mutation.
        async with repo.erasure_guard(int(created["id"])) as conn:
            await repo.update_request_status(
                int(created["id"]),
                "executing",
                connection=conn,
                user_id=target_uid,
                categories=["notes"],
            )
            await repo.update_request_status(
                int(created["id"]),
                "failed",
                connection=conn,
                user_id=target_uid,
                categories=["notes"],
                completed={},
                errors={"notes": "boom"},
            )
        async with pool.transaction() as conn:
            await conn.execute(
                "UPDATE data_subject_requests SET notes = ? WHERE id = ?",
                ("Erasure errors: ['boom']", int(created["id"])),
            )

        # Same actor replaying with original notes must succeed (not 409).
        replayed = await admin_data_subject_requests_service.record_data_subject_request(
            client_request_id="req-1",
            requester_identifier="user@example.com",
            request_type="erasure",
            categories=["notes"],
            notes="initial request note",
            principal=direct,
            users_repo=users_repo,
            requests_repo=repo,
            preview=preview,
        )
        assert replayed["id"] == created["id"]

        # Different impersonation actor must raise 409 conflict even with same user_id/notes.
        with pytest.raises(HTTPException) as exc_info:
            await admin_data_subject_requests_service.record_data_subject_request(
                client_request_id="req-1",
                requester_identifier="user@example.com",
                request_type="erasure",
                categories=["notes"],
                notes="initial request note",
                principal=impersonated,
                users_repo=users_repo,
                requests_repo=repo,
                preview=preview,
            )
        assert exc_info.value.status_code == 409

        # Replay with the same principal (matching intake_scope) but different initial notes still conflicts.
        with pytest.raises(HTTPException) as notes_exc_info:
            await admin_data_subject_requests_service.record_data_subject_request(
                client_request_id="req-1",
                requester_identifier="user@example.com",
                request_type="erasure",
                categories=["notes"],
                notes="tampered note",
                principal=direct,
                users_repo=users_repo,
                requests_repo=repo,
                preview=preview,
            )
        assert notes_exc_info.value.status_code == 409
    finally:
        await pool.close()


# --- PR #4661: admin_settings partial risk_weights, PG None parity/upsert, and PG catalog ---


@pytest.mark.asyncio
async def test_risk_weights_partial_null_invalid_and_inf_preserve_saved_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "settings.db"
    ensure_authnz_tables(db_path)
    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{db_path}"))
    await pool.initialize()
    try:
        monkeypatch.setattr(admin_settings_service, "get_db_pool", AsyncMock(return_value=pool))
        first = await admin_settings_service.set_risk_weights({"failed_logins": {"weight": 7, "cap": 40}})
        assert first["failed_logins"] == {"weight": 7, "cap": 40}

        # Partial update with None / unparseable / inf / bool must preserve saved values and never 500.
        second = await admin_settings_service.set_risk_weights(
            {
                "failed_logins": {"weight": None, "cap": float("inf")},
                "mfa_adoption": {"weight": "bad", "cap": True},
            }
        )
        assert second["failed_logins"] == {"weight": 7, "cap": 40}
        assert second["mfa_adoption"] == admin_settings_service._DEFAULT_RISK_WEIGHTS["mfa_adoption"]
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("returning_val", "expected_prev"), [(1, None), (None, "{}")])
async def test_admin_settings_repository_postgres_first_write_passes_none_and_upserts(
    returning_val: int | None,
    expected_prev: str | None,
) -> None:
    seen_previous: list[str | None] = []
    executed_sql: list[str] = []

    class _FakePgConn:
        async def fetchval(self, sql: str, *args):
            executed_sql.append(sql)
            if "RETURNING 1" in sql:
                return returning_val
            return "{}"

        async def execute(self, sql: str, *args):
            executed_sql.append(sql)

    class _FakePgPool:
        pool = object()

        def transaction(self):
            class _Tx:
                async def __aenter__(self_inner):
                    return _FakePgConn()

                async def __aexit__(self_inner, *_a):
                    return False

            return _Tx()

    def transform(prev: str | None) -> str:
        seen_previous.append(prev)
        return '{"ok": true}'

    out = await admin_settings_repository.modify_setting(cast(Any, _FakePgPool()), "k1", transform)
    assert out == '{"ok": true}'
    assert seen_previous == [expected_prev]
    assert any("ON CONFLICT (setting_key) DO UPDATE" in s for s in executed_sql)


def test_postgres_auth_catalog_validates_admin_settings_table() -> None:
    assert "admin_settings" in postgres_auth_catalog._STARTUP_COLUMNS
    assert postgres_auth_catalog._STARTUP_COLUMNS["admin_settings"] == {"setting_key", "value_json", "updated_at"}
    assert postgres_auth_catalog._STARTUP_NOT_NULL["admin_settings"] == {"value_json", "updated_at"}
    assert postgres_auth_catalog._PRIMARY_KEYS["admin_settings"] == ("setting_key",)
    assert postgres_auth_catalog._column_type_allowed("updated_at", "text", "admin_settings") is True
    assert postgres_auth_catalog._column_type_allowed("updated_at", "varchar", "admin_settings") is True
    assert postgres_auth_catalog._column_type_allowed("updated_at", "timestamptz", "admin_settings") is False
    assert postgres_auth_catalog._column_type_allowed("updated_at", "int4", "admin_settings") is False
