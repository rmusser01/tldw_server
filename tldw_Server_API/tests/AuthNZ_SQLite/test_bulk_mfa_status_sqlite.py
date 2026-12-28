"""SQLite coverage of scoped bulk MFA status."""

import sqlite3

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.services.admin_sessions_mfa_service import get_bulk_mfa_status
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user
from tldw_Server_API.tests.helpers.bulk_mfa_status import exercise_bulk_mfa_status


@pytest.mark.asyncio
async def test_bulk_mfa_status_sqlite(tmp_path, monkeypatch, fresh_services):
    path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(path)
    await exercise_bulk_mfa_status(pool, monkeypatch)


@pytest.mark.asyncio
async def test_team_only_mfa_read_requires_lead(tmp_path, monkeypatch, fresh_services):
    path = tmp_path / "teams.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(path)
    lead = await ensure_test_user(pool, "mfa-lead")
    member = await ensure_test_user(pool, "mfa-member")
    target = await ensure_test_user(pool, "mfa-target")
    # Legacy team-only rows exercise the fallback independently of shared org membership.
    with sqlite3.connect(path) as conn:
        org = conn.execute("INSERT INTO organizations(name) VALUES ('Readers')").lastrowid
        team = conn.execute("INSERT INTO teams(org_id,name) VALUES (?, 'Team')", (org,)).lastrowid
        conn.executemany(
            "INSERT INTO team_members(team_id,user_id,role) VALUES (?,?,?)",
            [(team, lead, "  Lead\t"), (team, member, "member"), (team, target, "member")],
        )
    assert await get_bulk_mfa_status(AuthPrincipal(kind="user", user_id=lead), [target]) == {target: False}
    assert await get_bulk_mfa_status(AuthPrincipal(kind="user", user_id=member), [target]) == {}
