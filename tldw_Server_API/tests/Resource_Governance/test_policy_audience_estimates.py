"""Disposable multi-organization policy audience and usage counts."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_scope_service


@pytest.mark.asyncio
async def test_audience_estimates_group_ten_thousand_requests_and_share_members_across_orgs(monkeypatch):
    from tldw_Server_API.app.services import governor_audiences

    now = datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(governor_audiences, "datetime", FrozenDatetime)
    estimate_audiences = governor_audiences.estimate_audiences

    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=[10, 20]))
    principal = AuthPrincipal(kind="user", user_id=7, roles=["admin"], org_ids=[10, 20])
    scopes = [("global", ""), ("org", "10"), ("org", "20"), ("org", "99"), ("user", "1"), ("role", "owner")]
    async with aiosqlite.connect(":memory:") as db:
        await db.executescript("""
            CREATE TABLE users (id INTEGER, role TEXT);
            CREATE TABLE roles (id INTEGER, name TEXT);
            CREATE TABLE user_roles (user_id INTEGER,role_id INTEGER,expires_at TEXT);
            CREATE TABLE org_members (user_id INTEGER,org_id INTEGER,status TEXT DEFAULT 'active');
            CREATE TABLE llm_usage_log (user_id INTEGER, ts TEXT, provider TEXT, status INTEGER, estimated INTEGER DEFAULT 0,
                cached_input_tokens INTEGER, cache_write_input_tokens INTEGER, cache_read_input_tokens INTEGER,
                billable_input_tokens INTEGER, estimate_source TEXT,
                prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER, total_cost_usd REAL, latency_ms REAL);
            INSERT INTO roles VALUES (1, 'owner');
            INSERT INTO user_roles VALUES (1, 1, NULL);
        """)
        await db.executemany("INSERT INTO users VALUES (?, 'member')", [(i,) for i in range(1, 1001)])
        await db.executemany("INSERT INTO org_members(user_id, org_id) VALUES (?, ?)",
                             [(i, 10 if i <= 500 else 20) for i in range(1, 1000)] + [(1, 20), (1000, 99)])
        cutoff = now - timedelta(days=1)
        in_window = (cutoff + timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
        in_window_with_offset = (cutoff + timedelta(seconds=1)).astimezone(timezone(timedelta(hours=-8)))
        before_window = (cutoff - timedelta(seconds=1)).isoformat()
        await db.executemany("INSERT INTO llm_usage_log(user_id, ts) VALUES (?, ?)",
                             [(i, in_window) for i in range(1, 1001) for _ in range(5)]
                             + [(i, now.isoformat()) for i in range(1, 1001) for _ in range(4)]
                             + [(i, in_window_with_offset.isoformat()) for i in range(1, 1001)]
                             + [(1, before_window), (1, (now + timedelta(seconds=1)).isoformat())])
        result = await estimate_audiences(db, principal, scopes)
        by_scope = {(row["scope"], row["scope_id"]): (row["users"], row["requests_24h"]) for row in result}
        assert by_scope == {("global", ""): (999, 9990), ("org", "10"): (500, 5000), ("org", "20"): (500, 5000),
                            ("org", "99"): (None, None), ("user", "1"): (1, 10), ("role", "owner"): (1, 10)}
        await db.execute("UPDATE org_members SET status='suspended' WHERE user_id=2 AND org_id=10")
        after_suspension = await estimate_audiences(db, principal, [("org", "10"), ("user", "2")])
        assert [(row["users"], row["requests_24h"]) for row in after_suspension] == [(499, 4990), (0, 0)]
        admin_scope_service.get_admin_org_ids.assert_awaited_with(principal, active_only=True, conn=db)
        await db.execute("DROP TABLE user_roles")
        missing_roles = await estimate_audiences(db, principal, [("role", "owner"), ("user", "9999")])
        assert missing_roles[0]["users"] is None
        assert missing_roles[1]["users"] == missing_roles[1]["requests_24h"] == 0
        monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=None))
        await db.execute("DROP TABLE org_members")
        missing_membership = await estimate_audiences(db, principal, [("org", "10"), ("global", "")])
        assert missing_membership[0]["users"] is None
        assert missing_membership[1]["users"] == 1000
        await db.execute("DROP TABLE llm_usage_log")
        unavailable_usage = await estimate_audiences(db, principal, [("global", "")])
        assert unavailable_usage[0]["users"] == 1000
        assert unavailable_usage[0]["requests_24h"] is None
