"""Read committed memberships on SQLite while a WAL writer is still active."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite
import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers import organization_membership

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestSQLiteMembership(organization_membership.TestOrganizationMembership):
    @pytest.fixture
    async def membership_pool(
        self, tmp_path: Path, monkeypatch, fresh_services
    ) -> AsyncIterator[database.DatabasePool]:
        path = tmp_path / "membership.db"
        monkeypatch.setenv("AUTH_MODE", "single_user")
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
        reset_settings()
        try:
            pool = await database.get_db_pool()
            ensure_authnz_tables(path)
            yield pool
        finally:
            reset_settings()

    async def test_lookup_traces_no_writer_reservation(self, memberships, monkeypatch) -> None:
        m = memberships
        statements = []
        configure = database.configure_sqlite_connection_async

        async def trace(conn: aiosqlite.Connection, **options: Any) -> None:
            await configure(conn, **options)
            await conn.set_trace_callback(statements.append)

        monkeypatch.setattr(database, "configure_sqlite_connection_async", trace)
        await m.repo.get_org_member(m.org, m.user)
        await m.repo.get_team_member(m.first, m.user)
        trace_sql = " ".join(" ".join(statements).upper().split())
        assert "FROM ORG_MEMBERS" in trace_sql and "FROM TEAM_MEMBERS" in trace_sql
        assert "BEGIN IMMEDIATE" not in trace_sql

    async def test_lookups_beside_wal_writer_read_committed_rows(self, memberships) -> None:
        m = memberships
        pool = m.repo.db_pool
        assert (await pool.fetchval("PRAGMA journal_mode")).lower() == "wal"
        org = await m.repo.get_org_member(m.org, m.user)
        team = await m.repo.get_team_member(m.first, m.user)
        async with pool.transaction() as conn:
            await _execute_membership_scope_sql(
                conn,
                "UPDATE main.org_members SET status='suspended' WHERE org_id=? AND user_id=?",
                (m.org, m.user),
                backend="sqlite",
            )
            await _execute_membership_scope_sql(
                conn,
                "UPDATE main.team_members SET status='suspended' WHERE team_id=? AND user_id=?",
                (m.first, m.user),
                backend="sqlite",
            )
            assert await m.repo.get_org_member(m.org, m.user) == org
            assert await m.repo.get_team_member(m.first, m.user) == team
        assert (await m.repo.get_org_member(m.org, m.user))["status"] == "suspended"
        assert (await m.repo.get_team_member(m.first, m.user))["status"] == "suspended"
