"""Unit tests for profile read budgets, batched org policies, and partial-error degradation."""

from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.DB_Management import Connectors_DB
from tldw_Server_API.app.core.exceptions import MembershipReadError
from tldw_Server_API.app.core.External_Sources import connectors_service
from tldw_Server_API.app.core.Usage import quota_resolver
from tldw_Server_API.app.core.UserProfiles import service
from tldw_Server_API.app.services import storage_quota_service

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [1, 1001])
async def test_policy_reads_are_batched(size, monkeypatch):
    """Readiness and data reads stay constant across duplicate and large ID lists."""
    async with aiosqlite.connect(":memory:") as conn:
        await connectors_service.upsert_policy(
            conn, 1, {"enabled_providers": ["drive", "notion"], "quotas_per_role": {"admin": 4}}
        )
        reads = []
        await conn.set_trace_callback(reads.append)
        ensure = AsyncMock(wraps=connectors_service._ensure_tables)
        monkeypatch.setattr(connectors_service, "_ensure_tables", ensure)
        summaries = await service.UserProfileService(conn)._build_org_policy_summaries([1, *range(1, size + 1)])
        assert len(summaries) == size
        assert summaries[1]["source"] == "db"
        assert summaries[1]["connectors"]["enabled_providers"] == ["drive", "notion"]
        assert summaries[1]["connectors"]["quotas_per_role"] == {"admin": 4}
        if size > 1:
            assert summaries[size]["source"] == "env_default"
        assert ensure.await_count == 1
        assert len([sql for sql in reads if "FROM org_connector_policy" in sql]) == 1


@pytest.mark.asyncio
async def test_get_policies_unwraps_database_pool():
    """Public get_policies and fetch_org_policies accept a DatabasePool wrapper."""
    async with aiosqlite.connect(":memory:") as conn:
        await connectors_service.upsert_policy(conn, 7, {"enabled_providers": ["gmail"]})

        class _PoolWrapper:
            @asynccontextmanager
            async def acquire(self):
                yield conn

        policies = await connectors_service.get_policies(_PoolWrapper(), [7, 8])
        assert policies[7]["enabled_providers"] == ["gmail"]
        assert 8 not in policies


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "teams", "user", "memberships", "team_members"])
async def test_combined_profile_matches_individual_sections(monkeypatch, failure):
    """Sharing a response preserves active-only inheritance, masking and real DB/membership errors."""
    uid = 72001
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    quota_resolver.invalidate_user(uid)
    catalog = service.load_user_profile_catalog().model_copy(deep=True)
    locale = "preferences.ui.locale"
    next(entry for entry in catalog.entries if entry.key == locale).sensitivity = "secret"
    monkeypatch.setattr(service, "load_user_profile_catalog", lambda: catalog)
    counts = Counter()
    orgs = [
        {"org_id": i, "role": "member", "status": status} for i, status in ((1, "inactive"), (2, None), (3, "active"))
    ]
    teams = [{"org_id": 2, "team_id": i, "role": "member", "override_eligible": i != 4} for i in (6, 5, 4)]
    theme = "preferences.ui.theme"
    density = "preferences.ui.density"
    quota = "limits.prompt_studio_max_concurrent_jobs"

    def reader(name, rows):
        async def read(_self, ids, **kwargs):
            counts[name] += 1
            if failure == name:
                if name in ("memberships", "team_members"):
                    raise MembershipReadError()
                raise DatabaseError("unavailable")
            if name in ("orgs", "teams"):
                return [row for row in rows if row[f"{name[:-1]}_id"] in ids]
            return rows

        return read

    monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_org_memberships_for_user", reader("memberships", orgs))
    monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_memberships_for_user", reader("team_members", teams))
    monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_active_team_memberships_for_user", reader("team_members", teams[:2]))
    monkeypatch.setattr(
        service.UserProfileOverridesRepo,
        "list_overrides_for_user",
        reader(
            "user",
            [
                {"key": locale, "value": "private-value"},
                {"key": theme, "value": "user"},
                {"key": "limits.audio_daily_minutes", "value": 17},
            ],
        ),
    )
    monkeypatch.setattr(
        service.OrgProfileOverridesRepo,
        "list_overrides_for_orgs",
        reader("orgs", [{"org_id": i, "key": density, "value": f"org-{i}"} for i in (3, 2, 1)]),
    )
    monkeypatch.setattr(
        service.TeamProfileOverridesRepo,
        "list_overrides_for_teams",
        reader(
            "teams",
            [
                {"team_id": i, "key": key, "value": value}
                for i in (6, 5, 4)
                for key, value in ((density, f"team-{i}"), (theme, "team"), (quota, i), ("limits.storage_quota_mb", i))
            ],
        ),
    )
    storage = SimpleNamespace(
        calculate_user_storage=AsyncMock(side_effect=RuntimeError("scan failure")),
        native_usage=AsyncMock(return_value={"bytes": 0}),
    )
    monkeypatch.setattr(storage_quota_service, "get_storage_service", AsyncMock(return_value=storage))
    profile = service.UserProfileService(await get_db_pool())
    monkeypatch.setattr(profile, "get_profile_version", AsyncMock(return_value=now))
    kwargs = {"user": {"id": uid, "created_at": now}, "security": {"mfa_enabled": True}, "include_sources": True}
    combined = await profile.build_profile(**kwargs, include_raw=True)
    full_counts = counts.copy()
    assert quota_resolver.cached_limits(uid) is None
    assert combined["quotas"]["audio"]["daily_minutes_limit"] == (17 if failure is None else None)
    for section in (*sorted(service.DEFAULT_SECTIONS), "raw_overrides"):
        raw = section == "raw_overrides"
        single = await profile.build_profile(**kwargs, sections={"identity" if raw else section}, include_raw=raw)
        key = "user" if section == "identity" else section
        assert single.get(key) == combined.get(key)
        assert single.get("section_errors", {}).get(section) == combined.get("section_errors", {}).get(section)
    assert "private-value" not in str(combined)
    if failure == "user":
        assert combined["section_errors"] == dict.fromkeys(
            ["preferences", "effective_config", "raw_overrides"], "failed_to_build"
        )
        assert "prompt_studio" not in combined["quotas"]
    else:
        assert combined["raw_overrides"]["user"][0]["masked"] is True
        assert combined["preferences"][theme] == {"value": "user", "source": "user"}
        assert combined["preferences"][locale]["value"] == "[REDACTED]"
        assert combined["preferences"]["preferences.ui.composer_enabled"] == {"value": False, "source": "default"}
        if failure in ("memberships", "team_members"):
            assert combined["section_errors"] == {"memberships": "failed_to_build"}
            assert density not in combined["preferences"]
        else:
            assert len(combined["memberships"]["teams"]) == 3
            assert {r["org_id"] for r in combined["raw_overrides"]["orgs"]} == {2, 3}
            if failure == "teams":
                assert combined["preferences"][density] == {"value": "org-2", "source": "org"}
                assert combined["raw_overrides"]["teams"] == []
            else:
                assert combined["preferences"][density] == {"value": "team-5", "source": "team"}
                assert combined["quotas"]["prompt_studio"]["limits"]["max_concurrent_jobs"] == 6
                assert combined["quotas"]["storage_quota_mb"] == 6
                assert {r["team_id"] for r in combined["raw_overrides"]["teams"]} == {5, 6}
    expected = {"memberships": 1, "user": 1}
    if failure != "memberships":
        expected["team_members"] = 1
        if failure not in ("user", "team_members"):
            expected.update(orgs=1, teams=1)
    assert full_counts == expected


@pytest.mark.asyncio
async def test_invalid_policy_does_not_hide_other_summaries(monkeypatch):
    """A malformed policy is unavailable and input dicts are not mutated in place."""
    rows = [
        {"org_id": 1, "enabled_providers": 7},
        {"org_id": 2, "enabled_providers": "notion"},
    ]
    monkeypatch.setattr(Connectors_DB, "fetch_org_policies", AsyncMock(return_value=rows))
    connection = SimpleNamespace(_is_sqlite=False)
    profile = service.UserProfileService(connection)
    summaries = await profile._build_org_policy_summaries([1, 2, 3])
    assert 1 not in summaries
    assert summaries[2]["connectors"]["enabled_providers"] == ["notion"]
    assert summaries[3]["source"] == "env_default"
    assert rows[1]["enabled_providers"] == "notion"


@pytest.mark.asyncio
async def test_strict_user_quota_bypasses_profile_summary(monkeypatch):
    """Strict admission must not treat an incomplete profile summary as unlimited."""
    uid = 72002
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    quota_resolver.invalidate_user(uid)
    monkeypatch.setattr(quota_resolver, "_load_limits", AsyncMock(side_effect=RuntimeError("db down")))
    with quota_resolver.profile_quota_summary(uid, {}):
        assert await quota_resolver.user_quota(uid, "limits.llm_calls_per_day") is None
        with pytest.raises(RuntimeError, match="db down"):
            await quota_resolver.user_quota(uid, "limits.llm_calls_per_day", strict=True)
